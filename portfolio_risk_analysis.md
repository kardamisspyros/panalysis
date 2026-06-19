# Portfolio & Risk Subsystem — Architecture Analysis

> Exhaustive documentation of the Portfolio & Risk tab and its supporting
> analytics/connector stack. Covers architecture, data flow, every function,
> sub-tab ↔ data-layer interaction, coupling points, and structural weaknesses.
>
> Files analysed:
> - `ui/tabs/portfolio_risk_tab.py`
> - `analytics/portfolio_schema.py`
> - `analytics/risk_engine.py`
> - `analytics/risk_history.py`
> - `builds/build_portfolio_tab.py`
> - `r_analytics/portfolio_analytics.R`
> - `connectors/yfinance_connector.py`
> - `connectors/ibkr_connector.py`
> - `connectors/base_connector.py`
> - `analytics/greeks_engine.py`

---

## 1. Architecture Overview

### 1.1 Layered design

The subsystem follows a deliberate three-layer separation, matching the build
spec in `builds/build_portfolio_tab.py` (Prompt 0/6: *"Strict separation:
connectors → analytics → UI; the risk engine is source-agnostic"*):

```
┌──────────────────────────────────────────────────────────────────┐
│  UI LAYER  (CustomTkinter)                                          │
│  ui/tabs/portfolio_risk_tab.py                                      │
│    PortfolioRiskTab (CTkFrame)         _TradeEntryToplevel          │
│      • top bar / positions / risk sub-tabs                          │
│      • owns connector + engines, orchestrates Refresh               │
└───────────────▲───────────────────────────────────────▲────────────┘
                │ Portfolio + market_data dict           │ RiskReport /
                │                                          │ RiskHistoryReport
┌───────────────┴──────────────┐   ┌──────────────────────┴────────────┐
│  CONNECTOR LAYER             │   │  ANALYTICS LAYER (source-agnostic)  │
│  connectors/                 │   │  analytics/                         │
│    base_connector.py (ABC)   │   │    portfolio_schema.py  (Pydantic)  │
│    yfinance_connector.py     │   │    risk_engine.py       (RiskEngine)│
│    ibkr_connector.py         │   │    risk_history.py      (history)   │
│                              │   │    greeks_engine.py     (Greeks)    │
└──────────────▲───────────────┘   └─────────────────────────────────────┘
               │ yfinance / IB Gateway
        ┌──────┴───────┐
        │ External I/O │  yfinance API, Interactive Brokers Gateway
        └──────────────┘

┌──────────────────────────────────────────────────────────────────┐
│  R ANALYTICS LAYER (offline, fully disconnected from this tab)     │
│  r_analytics/portfolio_analytics.R                                  │
│    trades_export.csv → tearsheet.pdf + r_analytics_output.json      │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 The contract between layers

- **Connector → UI/Analytics:** every connector returns the *same* shape:
  `tuple[Portfolio, dict]` where the dict is `market_data` keyed by
  `"{ticker}::{position_type}"`. This is the layer boundary contract.
- **Analytics is source-agnostic:** `RiskEngine.calculate(portfolio, market_data)`
  and `RiskHistoryEngine.compute(portfolio, total_mv)` never know whether data
  came from yfinance or IBKR. (Caveat: see §6 — `RiskEngine`/`RiskHistoryEngine`
  *do* call `yf.download` directly for historical returns/beta/sectors, so the
  "source-agnostic" claim only holds for the *live snapshot* path, not the
  historical-series path.)
- **R layer is an island:** `portfolio_analytics.R` operates on *closed trade
  history* (`trades_export.csv`) and emits `r_analytics_output.json`. Nothing in
  the Portfolio & Risk tab reads or writes those files. It is a separate data
  domain (realized trade P&L) from the tab's domain (open positions). There is
  **no live bridge** between the R layer and this subsystem.

### 1.3 Key types at a glance

| Type | Defined in | Purpose |
|------|-----------|---------|
| `StockPosition`, `OptionPosition` | `portfolio_schema.py` | Validated position records (Pydantic v2, discriminated union) |
| `Portfolio` | `portfolio_schema.py` | Container + duplicate-ticker validator |
| `BaseConnector` | `base_connector.py` | ABC: `source_name`, `get_portfolio()` |
| `YFinanceConnector`, `IBKRConnector` | `connectors/` | Concrete data sources |
| `RiskReport` + `StockRiskRow` + `OptionRiskRow` | `risk_engine.py` | Per-snapshot risk dataclasses |
| `RiskHistoryReport` | `risk_history.py` | Cached 1Y return series + lazy slicing |
| `PortfolioGreeks` / `OptionGreeks` | `greeks_engine.py` | Aggregate + per-option Greeks |
| `PortfolioRiskTab`, `_TradeEntryToplevel` | `portfolio_risk_tab.py` | The CTk UI |

---

## 2. Data Flow (connector → model → engine → UI)

### 2.1 The Refresh pipeline (happy path)

```
User clicks "Refresh"
   │
   ▼
PortfolioRiskTab._on_refresh()              [UI thread]
   │  guards against re-entry via self._loading
   ▼
threading.Thread(_fetch_and_render)         [worker thread]
   │
   ├─► connector.get_portfolio()            → (Portfolio, market_data)
   │       • YFinanceConnector: read JSON → Portfolio(**raw),
   │         then yfinance fast_info / option_chain per position
   │       • IBKRConnector: connect IB Gateway → ib.portfolio() → map
   │
   ├─► risk_engine.calculate(portfolio, market_data)   → RiskReport
   │       • yf.download 1Y returns (stocks + SPY)
   │       • build stock/option rows, weights, P&L
   │       • Sharpe / Sortino / maxDD / VaR / beta-wtd delta
   │       • sector weights (yf.Ticker.info, cached)
   │       • correlation matrix
   │       • greeks_engine.calculate(options, market_data)
   │
   ├─► history_engine.compute(portfolio, report.total_market_value)
   │                                         → RiskHistoryReport | None
   │       • yf.download ~380d closes (stocks + SPY)
   │       • build weighted daily port_returns + spy_returns
   │
   ▼
self.after(0, _apply_report, report, history_report, portfolio, market_data)
   │                                         [back on UI thread]
   ▼
_apply_report()
   ├─ cache report / history_report / portfolio / market_data
   ├─ reset self._pos_vars (all positions selected)
   ├─ _update_summary(report)         → top-bar labels
   ├─ _render_positions(report)       → positions scroll table
   ├─ _render_risk_panels(report)     → Greeks / Metrics / Correlation
   └─ _render_history(period, window) → History matplotlib figure
```

### 2.2 The position-filter pipeline (checkbox toggle)

```
User toggles a position checkbox / Select All / Deselect All
   │
   ▼
_on_position_toggle()                       [UI THREAD — see §6 weakness]
   ├─ collect selected pos_keys from self._pos_vars
   ├─ filter self._last_portfolio.positions
   ├─ portfolio.model_copy(update={"positions": filtered})
   ├─ risk_engine.calculate(filtered_portfolio, self._last_market_data)
   │        ⚠ this re-invokes yf.download synchronously on the UI thread
   ├─ _update_summary(report)
   └─ _render_risk_panels(report)
```

Note: the toggle path **does not** recompute history (`RiskHistoryReport` stays
as-of last Refresh) and **reuses the cached `market_data`** (no live re-fetch of
prices), but it *does* re-fetch 1Y returns/betas/sectors because those live
inside `RiskEngine.calculate`, not in `market_data`.

### 2.3 The trade-entry pipeline

```
"＋ Add Position" → _open_trade_form() → _TradeEntryToplevel
   │  (button disabled in Live/IBKR mode)
   ▼
user fills fields → _on_submit()
   ├─ validate ticker / numerics / dates (_parse_date)
   ├─ build payload dict (stock/etf vs option shape)
   └─ if connector is YFinanceConnector:
          connector.save_position(payload)
              → append raw dict to paper_portfolio.json (no re-validation)
   (UI is NOT auto-refreshed; user must click Refresh to see the new row)
```

### 2.4 The R analytics pipeline (separate, offline)

```
Python (elsewhere) export_trades_for_r() → trades_export.csv
   │
   ▼
Rscript portfolio_analytics.R
   ├─ load_trades / build_return_series (trade or daily xts)
   ├─ compute_metrics (PerformanceAnalytics)
   ├─ monte_carlo_drawdown (bootstrap)
   ├─ generate_charts → tearsheet.pdf
   └─ export_json → r_analytics_output.json
   (Python reads JSON on startup elsewhere — NOT in the portfolio risk tab)
```

---

## 3. Every Function and Its Role

### 3.1 `analytics/portfolio_schema.py`

| Symbol | Role |
|--------|------|
| `_parse_date(v)` | Coerces `date`/`datetime`/`str` into a `date`. Accepts ISO + `%d-%m-%Y`, `%d/%m/%Y`, `%m/%d/%Y`. Empty string → today. Raises `ValueError` otherwise. Shared by the schema validators **and** the trade-entry form. |
| `StockPosition` | Pydantic model: `ticker, position_type∈{stock,etf}, shares>0, avg_cost>0, entry_date, currency`. `_parse_entry_date` pre-validator runs `_parse_date`. |
| `OptionPosition` | Pydantic model: adds `option_type∈{call,put}, strike>0, expiry, contracts>0, avg_cost≥0`. `_parse_dates` pre-validator on `entry_date`+`expiry`. (1 contract = 100 shares — documented in build spec, enforced by ×100 multipliers in the engines.) |
| `Position` | Discriminated union on `position_type` — Pydantic picks the right model when loading JSON. |
| `Portfolio` | `portfolio_id, capital>0, currency, created_at, positions`. |
| `Portfolio.no_duplicate_type_ticker` | `model_validator(after)` — rejects duplicate `(ticker.upper(), position_type)`. Allows stock + option on the same ticker. |
| `Portfolio.open_positions()` | Returns all positions (placeholder; closed-position filtering not yet implemented). |

### 3.2 `connectors/base_connector.py`

| Symbol | Role |
|--------|------|
| `BaseConnector(ABC)` | The layer-boundary contract. |
| `source_name` (abstract property) | Human-readable source label. |
| `get_portfolio()` (abstract) | Returns `tuple[Portfolio, dict]`. |

### 3.3 `connectors/yfinance_connector.py`

| Symbol | Role |
|--------|------|
| `_PORTFOLIO_PATH` | `portfolios/paper_portfolio.json` (resolved relative to file). |
| `source_name` | `"yfinance (paper)"`. |
| `get_portfolio()` | Reads JSON → `Portfolio(**raw)`. For each stock/ETF: `yf.Ticker(t).fast_info.last_price` → `current_price` + `market_value`. For each option: `ticker.options` → `option_chain(expiry)` → match `strike`+type row → `lastPrice` + `impliedVolatility`. OS read error → `ConnectionError`. Per-position yfinance errors → logged, skipped, or `{last_price: None, implied_volatility: None}`. |
| `save_position(position_data)` | Appends a raw dict to the JSON positions list and rewrites the file (`default=str` for dates). **No Pydantic re-validation, no lock.** |

### 3.4 `connectors/ibkr_connector.py`

| Symbol | Role |
|--------|------|
| `HOST/PORT/CLIENT_ID` | `127.0.0.1:4002` (IB Gateway), client 1. |
| module-level `try import ib_insync` | Sets `_IB_AVAILABLE`; missing lib is non-fatal at import. |
| `source_name` | `"Interactive Brokers (live)"`. |
| `get_portfolio()` | Connects IB Gateway; `ConnectionRefusedError → ConnectionError`, `LoginFailed → PermissionError`. Maps `ib.portfolio()` items: STK→`StockPosition`, OPT→`OptionPosition` (parses `YYYYMMDD` expiry, `right`→call/put, `avgCost/multiplier`). Other secTypes skipped. `entry_date` forced to today (logged). Synthesises `Portfolio` (`capital` = Σ cost). Builds `market_data` from `marketPrice`/`marketValue`; **option IV is always `None`**. Always `ib.disconnect()` in `finally`. |

### 3.5 `analytics/risk_engine.py`

| Symbol | Role |
|--------|------|
| Constants | `_SPY_TICKER="SPY"`, `_HISTORY_PERIOD="1y"`, `_CORR_PERIOD="30d"` (**unused — see §6**), `_ANNUALISE=252`. |
| `StockRiskRow` / `OptionRiskRow` | Per-position result dataclasses. |
| `RiskReport` | Portfolio-level aggregate + row lists + `portfolio_greeks`. |
| `_safe_price(mdata, key, fallbacks)` | Helper to read `current_price` across keys. (**Defined but not called** in this file.) |
| `RiskEngine.__init__` | Holds an in-memory `_sector_cache` and a `GreeksEngine`. |
| `RiskEngine.calculate(portfolio, market_data)` | Orchestrator: split stock/option positions; fetch 1Y returns; build rows; total MV/P&L; weights; Sharpe/Sortino/maxDD; parametric VaR (`std·1.645·MV`); beta-weighted delta (**stocks only**); sectors; correlation; Greeks. Returns `RiskReport`. |
| `_fetch_returns(tickers, period)` | One `yf.download` for all tickers; returns `{ticker: daily-returns Series}`. Broad `except` → `{}`. |
| `_beta(ticker_returns, spy_returns)` | Cov-based beta vs SPY; `None` if <10 obs. |
| `_build_stock_rows(...)` | Reads `current_price`/`market_value` from `market_data`; computes P&L, P&L%, beta. `weight_pct` set later in `calculate`. |
| `_build_option_rows(...)` | Reads `last_price`; computes premium P&L. **Greeks fields hardcoded `None`** (populated separately via `portfolio_greeks`). |
| `_portfolio_returns(...)` | Cost-basis-weighted sum of daily stock returns (weight = `shares·avg_cost / total_mv`). |
| `_sharpe` / `_sortino` | Annualised mean/σ (Sortino uses downside σ). |
| `_max_drawdown` | Min of `(equity-peak)/peak` on cumprod equity. |
| `_fetch_sector(ticker)` | `yf.Ticker.info["sector"]`, cached in `_sector_cache`. |
| `_sector_weights(...)` | Aggregates MV by sector → % weights. |
| `_correlation(tickers, returns_1y)` | Correlation matrix from **1Y** returns (not 30d). 1 ticker → trivial `[[1.0]]`; <2 with data → empty. |

### 3.6 `analytics/risk_history.py`

| Symbol | Role |
|--------|------|
| Constants | `_SPY`, `_ANNUALISE=252`, `_PERIOD_DAYS={1M:30,3M:90,6M:180,1Y:365}`. |
| `RiskHistoryReport` | Dataclass holding full ~1Y `port_returns`, `spy_returns`, `total_market_value`. |
| `RiskHistoryReport.slice_and_compute(period, window)` | **Pure pandas, no I/O.** Slices to period, intersects port/SPY dates, requires `≥ max(window+5,10)` points (else `None`). Returns dict of `equity, benchmark, drawdown, sharpe, sortino, var_pct, beta` Series for charting. Called on every period/window selector change. |
| `RiskHistoryEngine.compute(portfolio, total_mv)` | Downloads ~380d closes (stocks + SPY) once; builds cost-basis-weighted `port_returns`; requires SPY present and ≥15 aligned days. Returns `RiskHistoryReport` or `None`. |

### 3.7 `analytics/greeks_engine.py`

| Symbol | Role |
|--------|------|
| `_RISK_FREE_TICKER = "^IRX"` | 13-week T-bill yield ticker. |
| `_fetch_risk_free_rate()` | `yf.Ticker("^IRX").fast_info.last_price / 100`; falls back to `0.05` on any failure. (Direct yfinance call → another analytics→yfinance leak, §5.3.) |
| `OptionGreeks` | Per-option dataclass: `ticker, strike, expiry, option_type, delta, gamma, theta, vega, iv`. |
| `PortfolioGreeks` | Aggregate: `net_delta, net_gamma, total_theta, net_vega, positions`. |
| `GreeksEngine.calculate(options, market_data, risk_free_rate=None)` | For each option: read `implied_volatility` from `"{t}::option"` and underlying `current_price` from `"{t}::stock"`/`"{t}::etf"`. Skip (with warning) if IV is `None`, no underlying price, or expired (`t≤0`). Compute Black-Scholes Greeks via `vollib.black_scholes.greeks.analytical`. Stores `theta × contracts·100` (position $ decay/day) and `vega × contracts·100 × 0.01` (per-1% move). Then aggregates. |

**Per-option scaling note:** `delta`/`gamma`/`iv` are stored **per share**
(unscaled); `theta`/`vega` are stored **position-dollar-scaled**. This asymmetry
matters for how the Greeks table reads (Delta is per-share, Theta/Vega are
whole-position).

**Import note:** it imports from `vollib`, not `py_vollib` (the build spec
called for `py_vollib`). These are different distributions — confirm the
installed package actually exposes `vollib.black_scholes.greeks.analytical`, or
this module fails at import. (See §6.15.)

### 3.8 `ui/tabs/portfolio_risk_tab.py`

**Module constants:** colour palette `_BG*/_T*/_GRN/_RED`, fonts `_FONT_*`,
column headers `_STOCK_COLS` / `_OPTION_COLS`.

#### `PortfolioRiskTab(ctk.CTkFrame)`

| Method | Role |
|--------|------|
| `__init__` | Instantiates `YFinanceConnector`, `RiskEngine`, `RiskHistoryEngine`; init caches (`_report`, `_history_report`, `_last_portfolio`, `_last_market_data`, `_pos_vars`, `_loading`); builds top bar / positions table / risk panels. |
| `_build_top_bar` | Source segmented button, Refresh, "Last updated", summary labels (Total/P&L/ΔNet/Θ), "＋ Add Position". |
| `_build_positions_table` | Title bar + Select/Deselect All + a `CTkScrollableFrame` for rows. |
| `_render_positions(report)` | Clears + renders stock header/rows then (separator) option header/rows; colours P&L green/red; builds `pos_key = "{ticker}::{type}"`. |
| `_render_header(parent, cols)` | Header row of labels. |
| `_render_pos_row(parent, pos_key, values, colors)` | Row **with** a selection checkbox bound to `_pos_vars[pos_key]` → `_on_position_toggle`. |
| `_render_data_row(parent, values, colors)` | Row **without** a checkbox (Greeks/metrics tables). |
| `_build_risk_panels` | Builds `CTkTabview` with `Greeks`, `Risk Metrics`, `Correlation`, `📊 History`; then `_build_history_tab()`. |
| `_render_risk_panels(report)` | Calls `_render_greeks` + `_render_metrics` + `_render_correlation`. |
| `_render_greeks(report)` | Per-option Greeks table + aggregate panel (Net Delta / Total Theta / Net Vega / Net Gamma). Placeholder if no Greeks. |
| `_render_metrics(report)` | VaR / Sharpe / Sortino / MaxDD / Beta-wtd delta rows + sector-weight rows. |
| `_render_correlation(report)` | matplotlib heatmap (`RdYlGn`, −1..1) embedded via `FigureCanvasTkAgg`. Placeholder if <2 equities. |
| `_build_history_tab` | Period (`1M/3M/6M/1Y`) + Rolling-window (`20d/30d/60d/90d`) segmented buttons + canvas frame + placeholder. |
| `_on_period_change` / `_on_window_change` | Re-render history with current selectors. |
| `_render_history(period, window)` | Guards on `_history_report`; `slice_and_compute`; placeholder/insufficient-data messaging; else `_draw_history_figure`. |
| `_draw_history_figure(data, period, window)` | 5-panel stacked figure: equity vs SPY, drawdown, rolling Sharpe/Sortino, rolling VaR, rolling beta. |
| `_update_summary(report)` | Updates top-bar labels (Total, P&L coloured, Net Δ, Θ/day, timestamp). |
| `_on_source_change(value)` | Swaps connector (`YFinance`↔`IBKR`); disables Add-Position in Live mode. |
| `_on_refresh` | Re-entry guard + spawns worker thread. |
| `_fetch_and_render` | **Worker thread:** connector → engine → history; `after(0, _apply_report)`. Catches `ConnectionError`/`PermissionError` → `_show_error`; broad `except` logged. Clears `_loading` in `finally`. |
| `_apply_report(report, history_report, portfolio, market_data)` | **UI thread:** caches everything, resets selection, renders all four sections. |
| `_show_error(msg)` | Renders an error label in the positions scroll. |
| `_on_position_toggle` | Filters portfolio by checked rows, recomputes via `RiskEngine.calculate`, re-renders summary + risk panels. **Runs on UI thread (blocking I/O — §6).** |
| `_on_select_all` / `_on_deselect_all` | Bulk-set `_pos_vars`; Select-All re-triggers toggle. |
| `_open_trade_form` | Opens `_TradeEntryToplevel`. |
| **Volatility methods** `_build_volatility_tab`, `_on_vol_ticker_change`, `_on_vol_period_change`, `_render_volatility`, `_draw_vol_figure` | **Orphaned / dead code** — never wired (see §6.1). Reference undefined `HV_WINDOWS`, `HV_COLORS`, `IV_RANK_LOW`, `IV_RANK_HIGH`, `self._tab_vol`, `self._iv_report`. |

#### `_TradeEntryToplevel(ctk.CTkToplevel)`

| Method | Role |
|--------|------|
| `__init__` | Stock/ETF/Option segmented selector; dynamic field frame; error label; Add button. |
| `_field(label, default)` | Builds a labelled `CTkEntry`. |
| `_clear_fields` | Destroys dynamic fields. |
| `_build_stock_fields` / `_build_option_fields` | Field sets per type (option adds call/put + strike + expiry + contracts + premium). |
| `_on_type_change` | Rebuilds fields on type switch. |
| `_show_form_error` | Sets the error label. |
| `_on_submit` | Validates ticker/numerics/dates (`_parse_date`), builds payload, calls `connector.save_position(...)` only for `YFinanceConnector`, closes. |

### 3.9 `r_analytics/portfolio_analytics.R`

| Function | Role |
|----------|------|
| dependency bootstrap | Installs/loads `PerformanceAnalytics, xts, zoo, jsonlite`. |
| `load_trades(path)` | Reads `trades_export.csv`, checks required cols, parses timestamps, drops OPEN trades, requires ≥10 closed. |
| `build_return_series(df, type)` | `"trade"` (one xts/trade) or `"daily"` (calendar-day buckets) decimal-return xts. |
| `infer_scale(df)` | Trades-per-year annualisation factor for trade series. |
| `compute_metrics(ret_xts, scale)` | Sharpe/Sortino/Calmar/Omega/maxDD/CVaR/VaR/return/σ + win-rate, avg win/loss, EV/trade. |
| `print_metrics` / `print_monte_carlo` | Console tear sheets. |
| `monte_carlo_drawdown(...)` | Non-parametric bootstrap (1000 sims, seed 42); DD/return/Sharpe distributions + Expected Shortfall. |
| `generate_charts(...)` | 3-page PDF: PerformanceSummary, MC histograms, MC equity-path fan. |
| `export_json(...)` | Flattens metrics+MC → `r_analytics_output.json`. |
| `run_analytics(...)` | Orchestrates 1–7; auto-runs when non-interactive. |

### 3.10 `builds/build_portfolio_tab.py`

Not runtime code — a one-shot **scaffolding driver**. Holds the 9 staged
prompts (Context + Tasks 1–8) that were fed to `claude -p` to build this
subsystem. `run_prompt` shells out to the `claude` CLI per stage; `main`
gates each stage on Enter/`stop`. Useful as the **original requirements
spec** (e.g. it is the canonical source for the connector contract, the IBKR
port 4002 default, and the "source-agnostic risk engine" rule), but it does
not participate at runtime.

---

## 4. How the Sub-Tabs Interact With the Data Layer

The bottom `CTkTabview` has four sub-tabs. All four are **pull-from-cache** —
they render from `self._report` / `self._history_report`, populated once per
Refresh. None of them call the connector or engines directly **except**
indirectly through the shared position-filter path.

| Sub-tab | Data source | Recompute trigger | Notes |
|---------|------------|-------------------|-------|
| **Greeks** | `report.portfolio_greeks` (`PortfolioGreeks.positions` + aggregates) | Refresh, position toggle | Only sub-tab fed by `greeks_engine`. Empty when no options or IV missing (always empty in IBKR mode — IV is `None`). |
| **Risk Metrics** | `report.var_95_1day, sharpe_ratio, sortino_ratio, max_drawdown, beta_weighted_delta, sector_weights` | Refresh, position toggle | All scalar fields from `RiskReport`. Sector rows from `sector_weights`. |
| **Correlation** | `report.correlation_matrix` (pandas → matplotlib heatmap) | Refresh, position toggle | Equities only; needs ≥2. |
| **📊 History** | `self._history_report.slice_and_compute(period, window)` | Refresh **and** its own period/window selectors (no recompute on position toggle) | The only sub-tab with **independent controls** that re-slice cached data without touching `report`. Pure-pandas, no I/O. |

Key asymmetry: **Greeks / Metrics / Correlation update on every position
toggle** (because `_on_position_toggle → _render_risk_panels`), but **History
does not** — it remains as-of the last full Refresh and ignores the position
filter entirely. So a user who deselects half the portfolio sees filtered
metrics but unfiltered history.

The (intended-but-dead) **Volatility** tab was designed to read a
`self._iv_report` with per-ticker HV/IV metrics, driven by a ticker dropdown +
period selector — but it is not built or populated (§6.1).

---

## 5. Coupling / Decoupling Points

### 5.1 Clean decoupling (working as designed)

- **Connector polymorphism.** `PortfolioRiskTab` holds `self._connector:
  BaseConnector` and swaps concrete classes in `_on_source_change`. The rest of
  the tab is agnostic. Adding a third source means implementing
  `BaseConnector` only.
- **Uniform connector return shape.** Both connectors return
  `tuple[Portfolio, dict]` with the same `"{ticker}::{type}"` market-data keys,
  so `RiskEngine` and the row builders consume either identically.
- **Schema as the shared currency.** `portfolio_schema.py` is the single source
  of truth imported by both connectors, both engines, and the UI form. Date
  parsing (`_parse_date`) is reused by the form, avoiding a second date parser.
- **History engine isolation.** `RiskHistoryReport` cleanly separates the
  expensive one-time download (`compute`, I/O) from cheap repeated slicing
  (`slice_and_compute`, pure pandas) — a good decoupling that makes the History
  selectors instant.
- **Greeks engine isolation.** Greeks math lives behind
  `GreeksEngine.calculate`; `RiskEngine` just forwards options + market_data and
  passes the result through.

### 5.2 Coupling points (intended)

- `PortfolioRiskTab` is the orchestrator and is coupled to **all** of:
  `Portfolio`, `_parse_date`, `RiskEngine`/`RiskReport`,
  `RiskHistoryEngine`/`RiskHistoryReport`, `BaseConnector`, `YFinanceConnector`,
  `IBKRConnector`. This is acceptable for a top-level view controller.
- `_TradeEntryToplevel` reaches into `self._parent._connector` and calls
  `save_position` — couples the form to the concrete `YFinanceConnector` API
  (guarded by `isinstance`).

### 5.3 Coupling points (problematic)

- **`save_position` is a `YFinanceConnector`-only method, not on `BaseConnector`.**
  The form special-cases it with `isinstance`. Persistence is therefore not part
  of the connector contract — write-back for any future source must re-solve
  this.
- **Analytics → yfinance leak.** Despite the "source-agnostic" design,
  `RiskEngine._fetch_returns`, `_fetch_sector`, and
  `RiskHistoryEngine.compute` import and call `yfinance` directly. For IBKR live
  data, the *snapshot* is from IBKR but the *historical series, betas, sectors,
  and correlation* are still pulled from yfinance — a hidden cross-source
  dependency the layering claims not to have.

---

## 6. Weaknesses & Redundancies

### 6.1 Dead / broken Volatility tab (high severity)

`portfolio_risk_tab.py:700–900` defines a full Volatility sub-tab
(`_build_volatility_tab`, `_render_volatility`, `_draw_vol_figure`, plus
`_on_vol_*` callbacks), but:

- `_build_risk_panels` only adds `Greeks / Risk Metrics / Correlation / History`
  — `_build_volatility_tab()` is **never called**.
- `self._tab_vol` and `self._iv_report` are **never initialized** anywhere.
- `HV_WINDOWS`, `HV_COLORS`, `IV_RANK_LOW`, `IV_RANK_HIGH` are referenced but
  **never imported or defined in this file**.

Any invocation of these methods raises `NameError`/`AttributeError`. The git
log (`92e7e80 feat: Volatility tab`, `16b3d73 feat(iv): add HV55 window`) shows
the tab was committed and then its wiring was apparently removed, leaving the
methods stranded. **Action: either re-wire (restore the constants import +
`_iv_report` population + `_build_volatility_tab()` call) or delete the dead
methods.** As-is it is pure liability.

### 6.2 Blocking network I/O on the UI thread (high severity)

`_on_position_toggle` runs as a CTk command callback (UI thread) and calls
`self._risk_engine.calculate(...)`, which calls `yf.download` and possibly
`yf.Ticker.info` (sector). Every checkbox toggle / Select-All / Deselect…→Select
freezes the GUI on a network round-trip. Refresh correctly uses a worker thread;
the toggle path does not. **Action: move the toggle recompute onto the same
worker-thread + `after(0, …)` pattern, or pre-compute returns/betas/sectors at
Refresh and pass them into a pure recompute that needs no I/O.**

### 6.3 Threading vs. the asyncio mandate (medium)

`CLAUDE.md` Hard Rule 2 mandates asyncio for all **new** I/O-bound code. The tab
uses `threading.Thread` for Refresh. This is new code, so it arguably violates
the mandate (though it works and the CTk/asyncio bridge is non-trivial). Worth a
conscious decision rather than drift.

### 6.4 Redundant / inconsistent return-weighting and downloads (medium)

- **Two downloads of the same data per Refresh.** `RiskEngine._fetch_returns`
  pulls 1Y for `stocks + SPY`; `RiskHistoryEngine.compute` separately pulls
  ~380d for `stocks + SPY`. Nearly identical data, two network calls. They could
  share one fetch.
- **Inconsistent portfolio-return weighting.** `RiskEngine._portfolio_returns`
  weights by `shares·avg_cost / total_mv` (cost basis over **market value**) —
  a unit mismatch (weights won't sum to 1). `RiskHistoryEngine` weights by
  `shares·avg_cost / total_cost` (consistent, sums to 1). Result: the Sharpe in
  **Risk Metrics** ≠ the rolling Sharpe in **History**, with no documented
  reason. Pick one weighting (market-value weights are the conventional choice).

### 6.5 VaR definitions differ across tabs (medium)

- Risk Metrics: `var_95_1day = port_std · 1.645 · total_mv` → **dollars**.
- History: `var_pct = roll_std · 1.645 · 100` → **% of portfolio/day**.

Both are labelled "VaR 95%". Different units and different return series. Fine if
intentional, but undocumented and easy to misread.

### 6.6 Options are excluded from most risk math (medium)

- `_portfolio_returns`, Sharpe, Sortino, max drawdown, VaR, correlation, and
  beta all use **stock positions only**.
- `beta_weighted_delta` sums **stock** beta·MV only — option delta is **not**
  included, despite the build spec (Prompt 5) calling for "stocks + options
  combined". The label "Beta-Wtd Delta" is therefore misleading.

### 6.7 Option Greek columns in the positions table are always blank (low/medium)

`_build_option_rows` hardcodes `delta=gamma=theta=vega=None`, so the option
rows' Delta/Theta/Vega/`_OPTION_COLS` cells always render `—`. Real Greeks exist
only in the separate **Greeks** sub-tab via `portfolio_greeks`. The table
columns are effectively dead unless wired to `portfolio_greeks` by ticker.

### 6.8 Unused/contradicted constants (low)

- `_CORR_PERIOD = "30d"` is defined but never used; `_correlation` actually runs
  on the **1Y** returns, contradicting the build spec ("Correlation matrix: 30d
  daily returns").
- `_safe_price(...)` is defined in `risk_engine.py` but never called.

### 6.9 yfinance API drift risk (low/medium)

`RiskHistoryEngine.compute` passes `show_errors=False` to `yf.download`. That
parameter was removed in recent yfinance versions; on such versions the call
raises `TypeError`, is swallowed by the broad `except`, returns `None`, and the
History tab silently shows "not enough data" with no error surfaced. Latent and
hard to diagnose.

### 6.10 Persistence robustness (low/medium)

`save_position` appends a **raw, unvalidated** dict to the JSON and rewrites the
whole file with no lock and no `Portfolio` re-validation. A duplicate
`(ticker, type)` (rejected at load by `no_duplicate_type_ticker`) can be written
successfully and then break the **next** `get_portfolio()`. Concurrent writes
(unlikely here, but) are unprotected. Validate the merged portfolio before
writing, and write atomically (temp + replace).

### 6.11 UX gaps (low)

- After `save_position`, the tab does not auto-Refresh — the new position is
  invisible until the user clicks Refresh.
- `_apply_report` clears `_pos_vars` on every Refresh, so any custom position
  selection is lost on each Refresh (all re-selected). May be intended, but it
  silently discards user state.
- IBKR live mode produces **no Greeks** (IV always `None`) and **no entry
  dates** (forced to today) — both are reasonable given IBKR limits but are not
  surfaced to the user in the UI.

### 6.13 `net_delta` aggregation reads the wrong contract count (HIGH severity)

In `GreeksEngine.calculate`:

```python
net_delta = sum(
    og.delta * options[i].contracts * 100
    for i, og in enumerate(results)
)
```

`results` is the **filtered** list (positions are `continue`-skipped on `iv is
None`, missing underlying, expiry `t≤0`, or BS calc error), but `i` indexes the
**original** `options` list. The moment any option is skipped, `results[i]` no
longer corresponds to `options[i]`, so each surviving option is multiplied by
**some other option's contract count**. It won't `IndexError` (since
`len(results) ≤ len(options)`), so the error is silent and produces a wrong Net
Delta. **Fix: store `contracts` on `OptionGreeks` and aggregate over `results`
directly** (the other three aggregates already iterate `results`).

### 6.14 Inconsistent Greek aggregation units (medium)

The four portfolio aggregates are not on the same scale:

- `net_delta` = Σ `delta · contracts · 100` → **position share-equivalent**.
- `total_theta`, `net_vega` = Σ of already position-$-scaled per-option values → **dollars**.
- `net_gamma` = Σ `og.gamma` → **raw per-share gamma, not × contracts·100**.

So `net_gamma` is the odd one out — unscaled while `net_delta` is scaled. The
Greeks tab presents them side by side as if comparable. Decide one convention
(position-scaled is the useful one) and apply it to gamma too.

### 6.15 `vollib` vs `py_vollib` import (medium)

`greeks_engine.py` imports `from vollib.black_scholes.greeks import analytical`,
but the build spec (Prompt 4) specified `py_vollib`. They are distinct PyPI
distributions with different top-level package names. If only `py_vollib` is
installed, this import fails and the entire Greeks path is dead (and, because
`risk_engine.py` imports `GreeksEngine` at module load, it would break
`RiskEngine` import too). Pin the actual dependency in requirements and confirm
the import path matches what is installed.

### 6.16 The R layer is orphaned relative to this subsystem (informational)

`portfolio_analytics.R` is well-built but operates on **closed-trade history**,
not the open-position portfolio this tab manages. There is no code path from the
Portfolio & Risk tab to the R analytics, nor does the tab consume
`r_analytics_output.json`. If a unified "portfolio tear sheet" is a goal, that
bridge does not exist today.

---

## 7. Summary of Recommended Actions (priority order)

1. **Resolve the dead Volatility tab** — re-wire (restore constants + `_iv_report`
   + `_build_volatility_tab()` call) or delete the orphaned methods. (§6.1)
2. **Move position-toggle recompute off the UI thread** or make it I/O-free. (§6.2)
3. **Fix `net_delta` contract-index misalignment** — aggregate over `results`,
   store `contracts` on `OptionGreeks`. (§6.13)
4. **Confirm the `vollib`/`py_vollib` dependency** so the Greeks path imports at
   all. (§6.15)
5. **Unify return-weighting** between `RiskEngine` and `RiskHistoryEngine` and
   **share a single 1Y download** per Refresh. (§6.4)
6. **Include option delta** in `beta_weighted_delta` (or rename the metric); fix
   `net_gamma` scaling. (§6.6, §6.14)
7. **Wire option Greeks into the positions table** from `portfolio_greeks`. (§6.7)
8. **Fix/justify VaR unit divergence** and document it. (§6.5)
9. **Validate + atomically write** in `save_position`; auto-Refresh after add. (§6.10/§6.11)
10. **Remove `show_errors=False`** (yfinance drift) and surface history download
    failures instead of swallowing them. (§6.9)
11. **Clean up dead constants** (`_CORR_PERIOD`, `_safe_price`) and align
    correlation period with intent. (§6.8)
