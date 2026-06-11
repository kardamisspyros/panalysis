# Phase 2 — Portfolio VaR / CVaR (Live)

**Ρόλος:** Υπολογισμός του "πόσο χάνω στη χειρότερη περίπτωση" για το συνολικό
portfolio, σε real-time. Εμφανίζεται live στο UI ως gauge + ιστορικό γράφημα.

## Math

### Parametric VaR (per position)
```
VaR_i(95%) = position_value_i × σ_i × z_{0.95}
           = (qty_i × price_i) × vol_i_annualized/√252 × 1.645
```

### Portfolio VaR (με correlations)
```
VaR_portfolio = √(w^T · Σ · w) × portfolio_value × z_{0.95}

Όπου:
  w = vector of position weights (% of portfolio)
  Σ = correlation matrix (από Phase 1)
  z_{0.95} = 1.645 (one-tailed 95%)
  z_{0.99} = 2.326 (one-tailed 99%)
```

### CVaR (Conditional VaR / Expected Shortfall)
```
CVaR(95%) ≈ VaR(95%) × φ(z_{0.95}) / (1 - 0.95)
           = VaR × 0.3989 / 0.05
           ≈ VaR × 1.25   (rough approximation)
```
Για ακριβή CVaR → R (historical simulation, portfolio_analytics.R).

## Tasks

### 2.1 — `portfolio_var.py`
```python
class PortfolioVaR:
    def __init__(self, confidence: float = 0.95)
    
    def compute_position_var(
        self, position: OpenPosition, vol: float
    ) -> float
        """VaR μιας θέσης (parametric). vol = annualized volatility."""
    
    def compute_portfolio_var(
        self,
        positions: list[OpenPosition],
        vols: dict[str, float],           # από GARCH/vol_targeting.py
        corr_matrix: dict[tuple,float],   # από correlation_engine.py
        portfolio_value: float,
    ) -> tuple[float, float]              # (VaR_usdt, VaR_pct)
    
    def compute_cvar_approx(self, var: float) -> float
        """Approximate CVaR = VaR × 1.25."""
    
    def get_var_history(self) -> list[tuple[datetime, float]]
        """Rolling history για time-series chart στο UI."""
```

### 2.2 — Integration με vol_targeting.py
- Η `VolatilityTargetSizer` ήδη υπολογίζει `σ_t` (GARCH volatility) ανά asset
- `PortfolioVaR` χρησιμοποιεί αυτή ακριβώς την `σ_t` — δεν υπολογίζει ξανά

### 2.3 — VaR history (για γράφημα)
- Αποθηκεύει rolling VaR % κάθε N λεπτά (default 5min)
- Deque με max 288 points (24h × 12 per hour)
- Εμφανίζεται ως time-series chart στο UI (Phase 7)

### 2.4 — Live CVaR Alert Gate
```
Κάθε 5 λεπτά (background thread):
  cvar_pct = compute_cvar_approx(portfolio_var) / portfolio_value
  Αν cvar_pct > CVAR_ALERT_THRESHOLD (default 0.05 = 5% NAV):
    → Telegram alert: "⚠️ Portfolio CVaR {X:.1f}% exceeds 5% NAV threshold"
    → UI badge αλλάζει σε κόκκινο
Anti-spam: max 1 alert per hour
```

### 2.5 — Tests
- Unit: portfolio με 1 position → portfolio VaR = position VaR
- Unit: 2 perfectly correlated positions → VaR ≈ sum (no diversification)
- Unit: 2 uncorrelated → VaR < sum (diversification benefit)
- Unit: VaR % ∈ (0, 100%)
- Unit: CVaR alert fires when cvar_pct > 5%, not when ≤ 5%

## Οπτικοποίηση (Phase 7 input)
- **VaR gauge:** κυκλικό dial 0→20%, κόκκινο αν >10%
- **CVaR badge:** πράσινο < 5% NAV / κόκκινο ≥ 5% NAV
- **VaR time-series:** line chart τελευταίας 24ωρας
- **Per-position VaR bar chart:** horizontal bars ανά symbol

## Files touched
- `portfolio_var.py` (νέο)
- `vol_targeting.py` (minor: expose `σ_t` για external use)

## Acceptance criteria
- `compute_portfolio_var()` επιστρέφει float ∈ (0, portfolio_value)
- 2 uncorrelated assets → lower portfolio VaR than sum of individual
- CVaR alert fires at > 5% NAV, anti-spam respected
- pytest green
