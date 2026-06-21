# Portfolio & Risk Subsystem — Improvement Plan

> Implementation plan to evolve the Portfolio & Risk tab from a reporting view
> into an institutional-grade risk tool, modelled on patterns from Bloomberg PORT,
> FactSet Portfolio Analytics, BlackRock Advisor Center 360°, and options-desk
> command grids.
>
> Companion to `portfolio_risk_analysis.md` (the architecture audit). Section
> references (§6.x) point at findings in that document.
>
> **Scope approved 2026-06-19:** Gate 0 + Tier 1 + Tier 2 + Tier 3, and **re-wire**
> the orphaned Volatility tab (not delete).

---

## Institutional patterns this plan imports

| Pattern | Source | Where it lands here |
|---|---|---|
| What-if scenario / factor shocks (underlying %, IV pts, rate bps, days-forward) | Bloomberg PORT scenario tab, BlackRock 360° | Tier 1.1 — new Scenario sub-tab + `scenario_engine.py` |
| Component / marginal contribution to risk ("which positions concentrate vs diversify") | FactSet Portfolio Analytics | Tier 1.2 — contribution panel in Correlation/Metrics |
| Fetch off the UI thread; cache analysis for instant slicing | Options-desk multithreading best practice; PORT cached navigation | Tier 1.3 — unified fetch + pure off-thread recompute |
| Hierarchical rollup → drill-down (group by underlying/strategy, subtotal, expand) | FactSet multi-level groupings, options "command grid" | Tier 2.4 — grouped positions view |
| Expiration / gamma urgency coloring (red < 7 DTE) | Options-desk visual convention | Tier 2.5 — DTE coloring + real Greeks in table |
| Greek risk limits + breach flags | Every options desk sets delta/vega/theta caps | Tier 2.6 — limit config + summary-bar breach highlight |

Sources:
- [Bloomberg PORT — Portfolio & Risk Analytics](https://www.bloomberg.com/professional/products/bloomberg-terminal/portfolio-analytics/)
- [Bloomberg — Build custom stress-test scenarios](https://www.bloomberg.com/professional/insights/trading/how-to-build-custom-scenarios-to-stress-test-your-portfolio/)
- [FactSet Portfolio Risk Analytics](https://www.factset.com/products-data/portfolio-risk-analytics)
- [BlackRock — Analyze Portfolio Risk](https://www.blackrock.com/us/financial-professionals/tools/analyze-portfolio-risk)
- [TradesViz — Options Command Center (portfolio-level Greeks hub)](https://www.tradesviz.com/blog/options-command-center/)

---

## Sequencing rule

Gate 0 → Tier 1 → Tier 2 → Tier 3. The hard dependency is **Gate 0 before Tier 1.2
and the Scenario engine**: both consume `PortfolioGreeks`, so a wrong `net_delta`
or a non-importing `greeks_engine` poisons every downstream feature. Within a tier,
items are independent and can be done in any order.

Each step below lists **Files**, **Change**, **Acceptance**. New Python files must
pass `ruff` + `mypy --strict --ignore-missing-imports` and carry full type
annotations (CLAUDE.md Hard Rule 3). No bare `except`.

---

## GATE 0 — Correctness (prerequisite, no new features depend on broken math)

### 0.1 Fix `net_delta` contract-index misalignment (§6.13, HIGH)
- **Files:** `analytics/greeks_engine.py`
- **Change:**
  - Add `contracts: int` to the `OptionGreeks` dataclass.
  - In `GreeksEngine.calculate`, set `contracts` on each `OptionGreeks` at
    construction time (inside the per-option loop, before the `continue` guards
    can desync indices).
  - Rewrite `net_delta` to aggregate over `results` directly:
    `net_delta = sum(og.delta * og.contracts * 100 for og in results)`.
    Remove the `enumerate(results)` + `options[i]` pattern entirely.
- **Acceptance:** unit test with a 3-option portfolio where the middle option is
  skipped (IV `None`); assert `net_delta` equals the sum over the two surviving
  options' own contract counts, not a shifted pairing.

### 0.2 Fix `net_gamma` scaling (§6.14, medium)
- **Files:** `analytics/greeks_engine.py`
- **Change:** scale gamma like delta —
  `net_gamma = sum(og.gamma * og.contracts * 100 for og in results)`.
  Document the convention at the top of the aggregation block: delta/gamma are
  position-share-scaled; theta/vega are position-dollar-scaled.
- **Acceptance:** Greeks tab shows gamma on the same per-contract·100 basis as
  delta; add an assertion in the test from 0.1.

### 0.3 Verify/pin the options-pricing dependency (§6.15, medium)
- **Files:** `requirements.txt` (or `pyproject.toml`), `analytics/greeks_engine.py`
- **Change:**
  - Run `python -c "from vollib.black_scholes.greeks import analytical"` in the
    project venv. If it fails, switch the import to `py_vollib.black_scholes.greeks`
    (the package the build spec named) and pin `py_vollib` in requirements.
  - Whichever resolves, pin the exact distribution + version.
- **Acceptance:** `import analytics.greeks_engine` succeeds in a clean venv built
  from requirements; `import analytics.risk_engine` (which imports GreeksEngine at
  module load) also succeeds.

---

## TIER 1 — Risk-engine differentiators

### 1.1 Scenario / what-if shock panel
- **Files (new):** `analytics/scenario_engine.py`
- **Files (edit):** `ui/tabs/portfolio_risk_tab.py`
- **Change:**
  - New `ScenarioEngine.shock(report, market_data, *, underlying_pct, iv_pts,
    rate_bps, days_forward) -> ScenarioResult`. **Pure compute, zero network I/O** —
    operates on the already-cached `RiskReport` / `PortfolioGreeks` / `market_data`.
    - Stocks: P&L delta = `shares · current_price · underlying_pct`.
    - Options: reprice via the existing Black-Scholes path with shocked spot
      (`S·(1+underlying_pct)`), shocked IV (`iv + iv_pts`), shocked rate, and
      reduced time-to-expiry (`t − days_forward/365`). Reuse `greeks_engine`'s BS
      call; factor the per-option BS price out of `GreeksEngine.calculate` into a
      shared helper so both Greeks and scenario repricing call it.
  - `ScenarioResult` carries: shocked total P&L ($ and %), shocked net delta/
    gamma/theta/vega, and a per-position breakdown.
  - New sub-tab "🎯 Scenario" in `_build_risk_panels`'s `CTkTabview`. Controls:
    underlying % slider (−20%..+20%), IV-points entry, rate-bps entry, days-forward
    entry, plus quick-preset buttons ("−5% / +1d", "2008-style −20%", "vol spike
    +10pts"). A "Run" button calls `ScenarioEngine.shock` and renders the result
    table + a delta-vs-current summary.
  - Because it is I/O-free, run it inline on the UI thread (no worker needed).
- **Acceptance:** with a known 1-stock + 1-call portfolio, a +0% / +0pts / +0bps /
  0d shock reproduces current P&L and Greeks (identity check); a −5% underlying
  shock moves option P&L in the direction and rough magnitude implied by its delta.

### 1.2 Component (marginal) contribution to risk
- **Files:** `analytics/risk_engine.py`, `ui/tabs/portfolio_risk_tab.py`
- **Change:**
  - In `RiskEngine.calculate`, after building the covariance/correlation of stock
    returns, compute per-position **contribution to portfolio volatility**:
    `MCTR_i = w_i · (Σ w)_i / σ_p`, and percent contribution `MCTR_i / σ_p`
    (sums to 100%). `w` = market-value weights (see Tier 3.7 — use the unified
    weighting). Store as a new field on `RiskReport`
    (`risk_contributions: dict[str, float]`).
  - Render a "Contribution to Risk" table under the Risk Metrics sub-tab (or a
    panel beside the correlation heatmap): ticker, weight %, risk contribution %,
    sorted descending. Color the top contributor.
- **Acceptance:** contributions sum to ~100% (±0.5% rounding); a single-stock
  portfolio reports 100% for that stock; adding a negatively-correlated position
  lowers the dominant name's contribution.

### 1.3 Unified data fetch + off-UI-thread recompute (§6.2 + §6.4)
- **Files:** `analytics/risk_engine.py`, `analytics/risk_history.py`,
  `ui/tabs/portfolio_risk_tab.py`
- **Change:**
  - **Single download per Refresh.** Introduce a small `MarketHistoryCache`
    (returns Series + closes for `stocks + SPY`, plus sector lookups) fetched once
    in the Refresh worker. Pass it into both `RiskEngine.calculate(...,
    history=cache)` and `RiskHistoryEngine.compute(..., history=cache)` instead of
    each doing its own `yf.download`. Keep the broad-`except → empty` fallback.
  - **Pure recompute for toggles.** Split `RiskEngine.calculate` into:
    (a) `fetch(...)` → returns the cache (network), and
    (b) `compute(portfolio, market_data, cache)` → pure, no I/O.
    `_on_position_toggle` calls only `compute(...)` against the cached returns/
    betas/sectors — so toggling never hits the network and never blocks the GUI.
  - If a future toggle genuinely needs fresh data, route it through the existing
    worker-thread + `self.after(0, ...)` pattern, never inline.
- **Acceptance:** instrument `yf.download` (counter/log) — one Refresh triggers
  exactly one returns download and one closes download (or a single shared one);
  toggling any checkbox triggers **zero** network calls and the UI stays
  responsive (no freeze) on a 10-position portfolio.
- **Note (CLAUDE.md Hard Rule 2 / §6.3):** Refresh stays on `threading.Thread`
  (existing, working). This is a conscious exception to the asyncio mandate for the
  CTk bridge; record the decision in the PR description rather than silently
  drifting. Do **not** convert to asyncio as part of this work.

---

## TIER 2 — Professional polish (matches desk look & feel)

### 2.4 Hierarchical grouped positions view
- **Files:** `ui/tabs/portfolio_risk_tab.py`
- **Change:**
  - Group positions by underlying ticker (stock + its options together). Render a
    group header row with **subtotals** (group market value, P&L, net delta from
    `portfolio_greeks`), then the member rows indented beneath.
  - Add expand/collapse per group (collapsed = header+subtotal only). Preserve the
    existing per-row selection checkboxes; group header gets a tri-state select.
  - Keep the flat fallback if a portfolio has no options (pure stock list).
- **Acceptance:** a portfolio with AAPL stock + AAPL call + TSLA stock shows two
  groups; AAPL group subtotal P&L equals the sum of its two rows; collapse hides
  member rows but keeps the subtotal.

### 2.5 DTE / gamma-urgency coloring + real Greeks in the positions table (§6.7)
- **Files:** `ui/tabs/portfolio_risk_tab.py`, `analytics/risk_engine.py`
- **Change:**
  - Add a **DTE** column to `_OPTION_COLS`; compute `(expiry − today).days`.
    Color the row amber for DTE ≤ 14, red for DTE ≤ 7 (gamma-risk convention).
  - Wire real per-option Greeks into the option rows by joining
    `report.portfolio_greeks.positions` to each option by
    `(ticker, strike, expiry, option_type)`. Replace the hardcoded `—` cells.
    (Note delta/gamma are per-share, theta/vega are position-$ — label the headers
    accordingly so the asymmetry from greeks_engine is explicit.)
- **Acceptance:** option rows show non-`—` delta/theta/vega matching the Greeks
  sub-tab; an option expiring in 5 days renders red; one expiring in 200 days
  renders normally.

### 2.6 Greek risk limits + breach flags
- **Files:** `ui/tabs/portfolio_risk_tab.py`, plus a small JSON config
  `portfolios/risk_limits.json`
- **Change:**
  - Config holds optional caps: `max_abs_net_delta`, `max_abs_net_vega`,
    `min_total_theta` (theta is typically negative for long options), etc.
  - On every `_update_summary`, compare aggregates against limits; when breached,
    color the corresponding top-bar label red and append a "⚠ limit" suffix.
  - Add a tiny limits editor (entries + Save) — optional; can be hand-edited JSON
    in v1.
- **Acceptance:** setting `max_abs_net_delta` below the current net delta turns the
  ΔNet label red with the warning suffix; raising it clears the flag on next
  Refresh/toggle.

---

## TIER 3 — Structural / semantic correctness cleanups

### 3.7 Unify return-weighting between RiskEngine and RiskHistoryEngine (§6.4)
- **Files:** `analytics/risk_engine.py`, `analytics/risk_history.py`
- **Change:** standardize on **market-value weights** (`shares · current_price /
  total_market_value`) in both `RiskEngine._portfolio_returns` and
  `RiskHistoryEngine`. Remove the cost-basis-over-market-value mismatch in
  RiskEngine (weights currently don't sum to 1). Tier 1.2 (contribution to risk)
  depends on this being consistent — do 3.7 before/with 1.2 if convenient.
- **Acceptance:** Metrics-tab Sharpe equals History-tab full-period Sharpe (same
  window) within rounding; portfolio-return weights sum to 1.0.

### 3.8 Include option delta in `beta_weighted_delta` or rename (§6.6)
- **Files:** `analytics/risk_engine.py`
- **Change:** either add option beta-weighted delta
  (`Σ option_delta · contracts · 100 · underlying_beta · price`) into
  `beta_weighted_delta`, or rename the metric to `beta_weighted_delta_stocks` and
  label it "Stocks only" in the UI. **Recommendation:** include options — the build
  spec (Prompt 5) called for combined, and an options book's delta is the point.
- **Acceptance:** a portfolio of one deep-ITM call (~delta 1.0) reports a
  beta-weighted delta close to holding the equivalent shares.

### 3.9 Reconcile VaR units across tabs (§6.5)
- **Files:** `analytics/risk_engine.py`, `analytics/risk_history.py`,
  `ui/tabs/portfolio_risk_tab.py`
- **Change:** keep both VaR figures but label them unambiguously — Metrics:
  "VaR 95% (1-day, $)"; History: "Rolling VaR 95% (1-day, %)". Add a one-line
  tooltip/caption noting they use different return series. Do **not** silently
  leave both labelled "VaR 95%".
- **Acceptance:** both tabs visibly carry unit labels; no two distinct numbers
  share the identical bare label "VaR 95%".

### 3.10 Re-wire the Volatility tab (§6.1) — **RE-WIRE, not delete**
- **Files:** `ui/tabs/portfolio_risk_tab.py`, and wherever the IV/HV report is
  produced (new `analytics/volatility_engine.py` if none exists)
- **Change:**
  - Define/import the missing module constants `HV_WINDOWS`, `HV_COLORS`,
    `IV_RANK_LOW`, `IV_RANK_HIGH` (the git history `92e7e80` / `16b3d73` shows the
    HV cone with the HV55 window — recover the intended values from those commits).
  - Initialize `self._tab_vol` by calling `_build_volatility_tab()` from
    `_build_risk_panels` (add it to the `CTkTabview` alongside the other sub-tabs).
  - Populate `self._iv_report` during Refresh: compute per-ticker HV (rolling
    realized vol over `HV_WINDOWS`) and IV Rank / IV Percentile from the option
    chain IV vs its 1Y range. Source the HV series from the **unified history
    cache** built in Tier 1.3 (no extra download). Feed the ticker dropdown from
    the portfolio's option underlyings.
  - Verify `_on_vol_ticker_change`, `_on_vol_period_change`, `_render_volatility`,
    `_draw_vol_figure` run without `NameError`/`AttributeError` once wired.
- **Acceptance:** the Volatility sub-tab appears, the ticker dropdown lists option
  underlyings, selecting one renders an HV cone + IV Rank/Percentile readout with
  no exceptions; switching ticker/period re-renders from cached data without a new
  network fetch.

---

## Testing & review checklist (applies across all tiers)

- New modules (`scenario_engine.py`, `volatility_engine.py`) pass
  `ruff` + `mypy --strict --ignore-missing-imports`, fully type-annotated.
- New unit tests: Gate 0 net_delta/net_gamma; 1.1 scenario identity + directional;
  1.2 contributions sum to 100%; 1.3 network-call counter (1 per Refresh, 0 per
  toggle); 3.7 Sharpe parity.
- `pytest` full suite stays green (currently 158 passing per project memory).
- **No security-reviewer trigger:** none of these files are in the Hard Rule 5
  list (`execution_engine.py`, `risk_manager.py`, `live_bridge.py`,
  `signal_consumer.py`, `order_manager.py`). Skip that review unless scope changes.
- Manual smoke: Refresh → toggle several positions (no freeze) → run a scenario →
  open Volatility tab → check limit breach coloring.

## Suggested PR breakdown

1. **PR-A (Gate 0):** greeks_engine fixes + dependency pin + tests. Small, blocking.
2. **PR-B (Tier 1.3):** unified fetch + pure recompute refactor. Enables 1.1/1.2
   and the vol tab to reuse the cache. Land before the feature PRs.
3. **PR-C (Tier 1.1 + 1.2):** scenario engine + contribution to risk.
4. **PR-D (Tier 2):** grouped view, DTE coloring + table Greeks, risk limits.
5. **PR-E (Tier 3 + 3.10):** weighting/beta/VaR cleanups + Volatility tab re-wire.

---

## Tier 4 (FUTURE / BACKLOG — not in the 2026-06-19 approved scope)

### 4.1 AI Narrative & Sentiment Layer (DeepSeek)

> Logged 2026-06-20 from a design discussion. **Read-only LLM commentary** over
> the already-computed risk numbers — NOT a new calculation engine, NOT wired into
> any execution/risk-gate decision. Decision: build the "explain the numbers" use
> case; **reject** the "LLM assembles the UI components" idea (see 4.2).

- **Files:** new `analytics/portfolio_narrator.py` (async DeepSeek client),
  `ui/tabs/portfolio_risk_tab.py` (new "AI Analysis" sub-tab + optional question
  input). Reuse the existing DeepSeek client/key from `supervisor/` — do not
  stand up a second integration.
- **Change:**
  - Serialize the current `RiskReport` (+ history/IV report) into a compact JSON
    payload: `var_95_1day`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`,
    `beta_weighted_delta`, `sector_weights`, `risk_contributions`, portfolio
    Greeks (net Δ/Θ/V/Γ), correlation summary, IV rank/percentile. **No recompute
    — read the report the engines already produced.**
  - Async call (Rule 2: asyncio, fire-and-forget from UI, `root.after(0, …)` to
    deliver the result). Show a spinner → render returned markdown narrative + a
    sentiment label (e.g. concentration risk, net directional bias, theta bleed).
  - Optional "ask about your portfolio" input → chat-over-portfolio answered from
    the same payload (the flexible path **instead of** dynamic UI generation).
  - Reuse the render-on-demand / `_risk_dirty` pattern already in the section.
- **Hard constraints:**
  - **Fail-closed:** missing API key / network error → tab shows "AI unavailable",
    silently skipped (same posture as the JSON bridge). Never blocks Refresh.
  - **No hallucinated numbers:** system prompt locks the payload as ground truth —
    "interpret only, never invent or recompute a figure." Low temperature.
  - **One-way:** narrative output never feeds back into `risk_manager` / execution
    or any signal. It is commentary, not a trading signal.
  - **Privacy note:** real positions leave the machine to DeepSeek's servers —
    flag this in the UI / make the tab opt-in.
- **Acceptance:** with a loaded portfolio, opening the AI tab returns a coherent
  narrative + sentiment referencing the actual computed figures, within a few
  seconds; with no API key the tab degrades gracefully; Refresh and all existing
  tabs are unaffected; `pytest` suite stays green.
- **Security review:** none of the touched files are in Hard Rule 5's list, so no
  security-reviewer trigger — unless the DeepSeek client is later given any write
  path, at which point re-evaluate.

### 4.2 Rejected: LLM-driven UI assembly

Explicitly **not** doing "tell the AI what you want and it places the components".
Both viable routes are bad for a single-user desktop tool: (a) LLM emits ctk code
that gets `exec()`-ed — brittle + security risk; (b) a constrained component
registry the LLM selects from — large build to replace something the developer
does directly in minutes. The flexibility the user actually wants is delivered by
the chat-over-portfolio input in 4.1, with zero layout regeneration.
