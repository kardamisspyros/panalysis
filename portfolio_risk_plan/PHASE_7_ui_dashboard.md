# Phase 7 — Portfolio Risk UI Dashboard

**Ρόλος:** Νέο tab "Portfolio Risk" στο CustomTkinter UI με live οπτικοποίηση
ΟΛΩΝ των portfolio risk metrics — γραφήματα, gauges, tables, heatmaps.

## Layout (tab structure)

```
┌─────────────────────────────────────────────────────┐
│  📊 PORTFOLIO RISK DASHBOARD                        │
├──────────────┬──────────────┬──────────────┬────────┤
│  VaR/CVaR    │  Drawdown    │  Exposure    │ Status │
│  gauge       │  progress    │  breakdown   │  CBs   │
├──────────────┴──────────────┴──────────────┴────────┤
│  [Panels below — scrollable]                        │
├─────────────────────────────────────────────────────┤
│  VaR TIME SERIES (24h line chart)                   │
├─────────────────────────────────────────────────────┤
│  CORRELATION HEATMAP                                │
├─────────────────────────────────────────────────────┤
│  SIGNAL RANKING TABLE                               │
├─────────────────────────────────────────────────────┤
│  KELLY STATS TABLE                                  │
└─────────────────────────────────────────────────────┘
```

## Charts & Widgets (αναλυτικά)

### 7.1 — VaR Gauge (Matplotlib arc)
- Κυκλικό dial: 0% → 20%
- Zone: 0-5% πράσινο, 5-10% κίτρινο, >10% κόκκινο
- Υποτίτλοι: "VaR 95%: $X | CVaR: $Y"
- Update: κάθε 30 δευτερόλεπτα (δεν χρειάζεται tick-by-tick)

### 7.2 — Daily DD Progress Bar (CTk ProgressBar)
- Horizontal bar: 0% → max_daily_dd_pct
- Χρώμα: πράσινο → κίτρινο (50%) → κόκκινο (80%)
- Label: "Daily DD: {X:.2f}% / {max:.0f}%"
- Circuit Breaker indicator: 🟢 / 🔴

### 7.3 — Exposure Breakdown (Matplotlib horizontal bars)
- Ανά symbol: exposure_usdt + % of portfolio
- Stacked αν και Long και Short στο ίδιο symbol
- Color: Long=πράσινο, Short=κόκκινο
- Max concentration line (κόκκινη κάθετη γραμμή)

### 7.4 — Circuit Breaker Status Panel (CTk)
```
CB-1 Daily DD:   🟢 OK  (2.1% / 3.0%)
CB-2 Max DD:     🟢 OK  (4.2% / 10.0%)
CB-3 Concentr.:  🟢 OK  (max 18% - AAPL)
CB-4 Exposure:   🟡 WARN (85% / 90%)
CB-5 Sector:     🟢 OK

[Reset Daily DD] [Acknowledge Max DD]
```

### 7.5 — VaR Time Series (Matplotlib line chart)
- X: τελευταίες 24 ώρες
- Y: VaR % of portfolio
- Horizontal limit line: configurable threshold
- Rolling average overlay
- Blit-optimized (ενημερώνεται κάθε 5 λεπτά)

### 7.6 — Correlation Heatmap (Matplotlib imshow)
- NxN matrix (N = αριθμός tracked assets)
- Colormap: RdBu (κόκκινο=+1, μπλε=-1, λευκό=0)
- Annotations: τιμές correlation σε κάθε cell
- Diagonal = 1.0 (excluded from colormap)
- Update: κάθε 5 λεπτά (TTL-based)

### 7.7 — Signal Ranking Table (CTkScrollableFrame)
```
Rank | Symbol | Dir | Score | p_meta | P_trend | InvVol | Allocated $
  1  | AAPL   | BUY | 0.82  | 0.68   | 0.91    | 1.23   | $850
  2  | BTC    | BUY | 0.71  | 0.61   | 0.85    | 0.98   | $735
  3  | ETH    | SELL| 0.55  | 0.54   | 0.72    | 0.87   | $567
```
- Color-coded score: >0.7 πράσινο, 0.5-0.7 κίτρινο, <0.5 κόκκινο

### 7.8 — Kelly Stats Table (CTkScrollableFrame)
```
Symbol | Dir  | Trades | Win%  | AvgWin | AvgLoss | f*    | f/4   | Conf
AAPL   | BUY  | 47     | 58.5% | $124   | $89     | 0.24  | 0.06  | HIGH
BTC    | BUY  | 23     | 52.2% | $98    | $102    | 0.04  | 0.01  | MED
ETH    | SELL | 8      | 62.5% | $145   | $67     | 0.42  | 0.10  | LOW*
```
*LOW confidence: <10 trades → shown in amber

## Tasks

### 7.1 — Tab scaffold
- Νέο tab "📊 Portfolio" στο CTkTabview (ui_builder.py)
- Lazy build (φτιάχνεται μόνο την πρώτη φορά που ανοίγει)
- Scrollable outer frame

### 7.2 — Metrics row (gauges + bars)
- 4 CTkFrame panels: VaR gauge, DD bar, Exposure bars, CB status
- Matplotlib figures embedded σε CTkFrame via FigureCanvasTkAgg

### 7.3 — Charts (5 Matplotlib figures)
- VaR time series
- Correlation heatmap
- Exposure breakdown
- Signal ranking (table σε Matplotlib ή CTk)
- Kelly stats (table σε CTk)

### 7.4 — Update scheduler
- `main.py`: νέο `_refresh_portfolio_dashboard()` method
- Calls: portfolio_state → var_engine → correlation_engine → kelly_sizer
- Schedules via `root.after(30000, ...)` (30 seconds)
- Blit για time-series, full redraw για heatmap (5min interval)

### 7.5 — Settings in strategy JSON
- Correlation heatmap threshold highlight: configurable
- VaR warning level: configurable
- All CB thresholds: editable via UI sliders → saved in strategy JSON

## Files touched
- `ui_builder.py` (νέο tab + all widgets)
- `main.py` (refresh scheduler)

## Acceptance criteria
- Tab opens without crash (even with 0 open positions)
- All charts render with mock data (no crashes on missing data)
- Heatmap shows N×N grid for N tracked assets
- Update runs without blocking UI (no lag)
- pytest green (UI tests: verify tab is created, no AttributeError)
