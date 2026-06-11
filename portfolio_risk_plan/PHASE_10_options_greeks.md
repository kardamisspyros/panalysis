# Phase 10 — Options & Greeks

**Ρόλος:** Υπολογισμός και παρακολούθηση Greeks (Δ, Θ, ν, Γ) για options θέσεις.
Ενεργοποιείται **μόνο** όταν το portfolio περιέχει options. Για pure equity/ETF/index
portfolios χωρίς options → module αδρανοποιείται αυτόματα (no-op).

## Greeks — Ορισμοί

```
Δ (Delta)   = dV/dS  — μεταβολή αξίας option ανά $1 κίνηση υποκείμενου
Γ (Gamma)   = dΔ/dS  — μεταβολή Delta ανά $1 κίνηση (καμπυλότητα)
Θ (Theta)   = dV/dt  — ημερήσια φθορά αξίας από χρόνο
ν (Vega)    = dV/dσ  — μεταβολή αξίας ανά 1% μεταβολή implied volatility
```

## Math — Black-Scholes Greeks

```python
# Inputs
S  = current price of underlying
K  = strike price
T  = time to expiration (years)
r  = risk-free rate (10y Treasury yield)
σ  = implied volatility (from market data or GARCH estimate)

# Intermediate
d1 = (ln(S/K) + (r + σ²/2) × T) / (σ × √T)
d2 = d1 − σ × √T

# Greeks (Call)
Delta_call = N(d1)
Gamma      = N'(d1) / (S × σ × √T)
Theta_call = −(S × N'(d1) × σ) / (2√T) − r × K × e^(−rT) × N(d2)
Vega       = S × N'(d1) × √T  [per 1% change in vol → divide by 100]

# Greeks (Put) — via Put-Call Parity
Delta_put  = N(d1) − 1
Theta_put  = −(S × N'(d1) × σ) / (2√T) + r × K × e^(−rT) × N(−d2)
```

## Portfolio-Level Net Greeks

```
Net_Delta = Σ (position_size_i × Delta_i)
Net_Gamma = Σ (position_size_i × Gamma_i)
Net_Theta = Σ (position_size_i × Theta_i)   [daily P&L from time decay]
Net_Vega  = Σ (position_size_i × Vega_i)    [P&L per 1% IV change]
```

## Alert Thresholds (configurable)

```
|Net_Delta| > max_net_delta   → "⚠️ High directional exposure"
Net_Theta < min_theta_daily   → "⚠️ High daily time decay"
|Net_Vega| > max_net_vega     → "⚠️ High volatility exposure"
```

## Tasks

### 10.1 — `options_greeks.py`
```python
@dataclass
class OptionPosition:
    symbol: str             # underlying (e.g. "SPY")
    option_type: str        # "call" | "put"
    strike: float
    expiry: date
    contracts: int          # number of contracts (100 shares each)
    implied_vol: float      # σ (decimal, e.g. 0.20 = 20%)
    underlying_price: float # S (current)

@dataclass
class GreeksResult:
    delta: float
    gamma: float
    theta: float    # per day
    vega: float     # per 1% IV change

@dataclass
class PortfolioGreeks:
    net_delta: float
    net_gamma: float
    net_theta: float
    net_vega: float
    positions: list[tuple[OptionPosition, GreeksResult]]
    has_options: bool   # False → all zeros, module inactive

@dataclass
class GreeksConfig:
    enabled: bool = True
    risk_free_rate: float = 0.045       # 10y Treasury, update periodically
    max_net_delta: float = 100.0        # alert threshold
    min_theta_daily: float = -50.0      # alert if daily decay > $50
    max_net_vega: float = 500.0         # alert if vega exposure > $500 per 1%

class OptionsGreeksCalculator:
    def __init__(self, cfg: GreeksConfig)

    def compute_greeks(self, position: OptionPosition) -> GreeksResult
        """Black-Scholes Greeks για μία option θέση."""

    def compute_portfolio_greeks(
        self, positions: list[OptionPosition]
    ) -> PortfolioGreeks
        """Aggregated net Greeks. Empty list → has_options=False."""

    def check_alerts(self, pg: PortfolioGreeks) -> list[str]
        """Returns list of alert messages (empty if all OK)."""
```

### 10.2 — Option position detection
- `PortfolioState` (Phase 1) αποκτά `option_positions: list[OptionPosition]`
- Ο χρήστης εισάγει options manually μέσω UI (Phase 7 input panel)
- Εναλλακτικά: αυτόματη ανάγνωση από broker API αν διαθέσιμο (Freedom24)

### 10.3 — Integration με risk_manager.py
- Αν `portfolio_greeks.has_options == True`:
  - Εκτελεί `check_alerts()` → Telegram alert αν threshold exceeded
  - Εμφανίζει Greeks στο UI (Phase 7)
- Αν `has_options == False`: module αδρανοποιείται εντελώς (zero overhead)
- ΔΕΝ μπλοκάρει trades based on Greeks (informational + alerting only)
- ⚠️ security-reviewer αν αγγιχθεί risk_manager.py

### 10.4 — Tests
- Unit: known BS inputs → expected Delta/Gamma/Theta/Vega (vs published tables)
- Unit: ATM call Δ ≈ 0.5, ITM call Δ → 1.0, OTM call Δ → 0.0
- Unit: empty positions → has_options=False, all Greeks = 0
- Unit: alerts fire at threshold, not below

### 10.5 — UI display (Phase 7 input)
- **Greeks panel** στο Portfolio tab (εμφανίζεται μόνο αν has_options=True):
  - Net Δ, Γ, Θ ($/day), ν ($/1% IV) — color-coded vs thresholds
  - Per-position breakdown table
  - "Add Option Position" manual entry form
- Αν has_options=False: panel hidden / "No options in portfolio"

## Files touched
- `options_greeks.py` (νέο)
- `portfolio_state.py` (add option_positions field)
- `risk_manager.py` (minor: Greeks alerts — ⚠️ security-review)
- `ui_builder.py` (Greeks panel in Portfolio tab)

## Acceptance criteria
- BS formula correct (ATM call Δ = 0.5 ± 0.01)
- Empty portfolio → no-op (no crash, zero overhead)
- Alerts fire correctly at threshold
- has_options=False → Greeks panel hidden in UI
- pytest green (numerical accuracy tests)
