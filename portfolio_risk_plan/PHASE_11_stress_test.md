# Phase 11 — Weekly Stress Test & Scenario Analysis

**Ρόλος:** Αυτόματη εβδομαδιαία προσομοίωση ακραίων σεναρίων στο τρέχον portfolio.
Εκτελείται κάθε Κυριακή (ή manually) και παράγει report για τον user.

## Σενάρια

### SC-1: Market Crash −20%
```
Κάθε equity/ETF/index θέση: price × 0.80
Commodities: price × 0.85 (μικρότερη επίδραση)
Implied Vol: × 1.5 (VIX spike συνοδεύει crash)
→ Υπολογισμός: new_portfolio_value, drawdown_pct, margin_calls
```

### SC-2: Severe Market Crash −30%
```
Κάθε equity/ETF/index θέση: price × 0.70
Implied Vol: × 2.0
→ Υπολογισμός: new_portfolio_value, drawdown_pct
```

### SC-3: VIX Spike (Volatility Shock)
```
Implied Vol: × 3.0 (e.g. VIX 15 → 45)
Equity prices: × 0.90 (−10% concurrent)
Options Vega P&L: Net_Vega × (new_vol − current_vol)
→ Επίδραση κυρίως σε options θέσεις
```

### SC-4: 3-Sigma Move (Tail Risk)
```
Κάθε θέση: price × (1 − 3 × daily_vol)  [worst case]
               price × (1 + 3 × daily_vol)  [best case]
daily_vol = σ_annualized / √252 (από vol_targeting.py)
→ Παράγει min/max portfolio value range
```

### SC-5: Sector Concentration Shock
```
Το μεγαλύτερο sector του portfolio: −40%
Υπόλοιπα sectors: −10%
→ Αποκαλύπτει concentration risk
```

## Output — Stress Test Report

```
WEEKLY STRESS TEST REPORT — {date}
Portfolio NAV: ${current_nav:,.0f}

Scenario          | Portfolio After | Loss $    | Loss %  | CB-2 Triggered?
SC-1 Market −20%  | $XX,XXX         | −$X,XXX   | −XX.X%  | YES/NO
SC-2 Market −30%  | $XX,XXX         | −$X,XXX   | −XX.X%  | YES/NO
SC-3 VIX Spike×3  | $XX,XXX         | −$X,XXX   | −XX.X%  | YES/NO
SC-4 3σ Worst     | $XX,XXX         | −$X,XXX   | −XX.X%  | YES/NO
SC-5 Sector Shock | $XX,XXX         | −$X,XXX   | −XX.X%  | YES/NO

⚠️ WARNINGS:
- SC-1 would breach CB-2 max drawdown limit (10%)
- SC-4 3σ worst case: −XX.X% exceeds daily loss limit
```

## Tasks

### 11.1 — `stress_tester.py`
```python
@dataclass
class ScenarioResult:
    scenario_id: str        # "SC-1" κ.λπ.
    scenario_name: str
    portfolio_value_after: float
    loss_usdt: float
    loss_pct: float
    cb2_triggered: bool     # would −10% DD limit be hit?
    cb1_triggered: bool     # would daily loss limit be hit?
    greeks_pnl: float       # options Greeks P&L (0 if no options)

@dataclass
class StressTestReport:
    timestamp: datetime
    portfolio_nav: float
    results: list[ScenarioResult]
    warnings: list[str]     # human-readable alert strings

@dataclass
class StressTestConfig:
    enabled: bool = True
    run_day: str = "Sunday"     # day of week for auto-run
    run_hour: int = 18          # local time (18:00)
    scenarios: list[str] = field(default_factory=lambda: ["SC-1","SC-2","SC-3","SC-4","SC-5"])
    notify_telegram: bool = True

class StressTester:
    def __init__(
        self,
        portfolio: PortfolioState,
        var_engine: PortfolioVaR,
        greeks_calc: OptionsGreeksCalculator | None,
        vol_sizer: VolatilityTargetSizer,
        cfg: StressTestConfig,
    )

    def run_scenario(self, scenario_id: str) -> ScenarioResult

    def run_all(self) -> StressTestReport

    def save_report(self, report: StressTestReport, path: str) -> None
        """Αποθηκεύει ως JSON + Markdown στο reports/ φάκελο."""
```

### 11.2 — Scheduler (εβδομαδιαίο auto-run)
- Background thread: κάθε Κυριακή 18:00 (local time) → `stress_tester.run_all()`
- Αποτέλεσμα: αποθηκεύεται σε `reports/stress_{date}.json` + `reports/stress_{date}.md`
- Telegram notification: σύντομο summary + warnings
- Manual trigger: κουμπί "Run Stress Test Now" στο UI

### 11.3 — Integration
- `StressTester` instantiated στο `main.py` μαζί με τα άλλα subsystems
- Χρησιμοποιεί `vol_targeting.py` για `σ_t` ανά asset
- Χρησιμοποιεί `PortfolioState` για ανοιχτές θέσεις
- Χρησιμοποιεί `OptionsGreeksCalculator` αν υπάρχουν options (αλλιώς None)

### 11.4 — Tests
- Unit: SC-1 με γνωστά inputs → expected portfolio_value_after
- Unit: empty portfolio → all scenarios show 0 loss
- Unit: warnings generated when loss_pct > CB-2 threshold
- Unit: `save_report()` παράγει valid JSON

### 11.5 — UI display (Phase 7 input)
- **Stress Test panel** στο Portfolio tab:
  - Πίνακας αποτελεσμάτων ανά σενάριο (color-coded: πράσινο/κίτρινο/κόκκινο)
  - Timestamp τελευταίου run
  - Κουμπί "Run Stress Test Now"
  - Warnings section (bold red αν CB triggered)
- Last report αποθηκεύεται και φορτώνεται αυτόματα στο UI

## Files touched
- `stress_tester.py` (νέο)
- `main.py` (instantiate + weekly scheduler)
- `ui_builder.py` (Stress Test panel in Portfolio tab)
- `Telegram_notifier.py` (stress test summary message)
- `reports/` φάκελος (δημιουργία αν δεν υπάρχει)

## Acceptance criteria
- SC-1 σε γνωστό portfolio παράγει σωστό loss_pct
- Auto-scheduler τρέχει κάθε Κυριακή 18:00 (tested with mock clock)
- Report αποθηκεύεται σε JSON + Markdown
- Empty portfolio → no crash, all losses = 0
- pytest green
