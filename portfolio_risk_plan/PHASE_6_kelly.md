# Phase 6 — Kelly Criterion Position Sizing

**Ρόλος:** Optimal position sizing βάσει historical win rate και payoff ratio,
ανά (symbol, strategy, direction). Χρησιμοποιείται ΩΣ BASE SIZE αντί για fixed USDT.

## Math

### Classical Kelly
```
f* = (p × b - q) / b

Όπου:
  p = win rate (fraction of winning trades)
  q = 1 - p (loss rate)
  b = avg_win / avg_loss (payoff ratio)

  f* = fraction of capital to risk per trade
```

### Fractional Kelly (Quarter Kelly — SAFE default)
```
f_quarter = f* / 4

Γιατί Quarter: Full Kelly maximizes long-run growth but has enormous variance.
Quarter Kelly gives ~75% of the growth with dramatically lower drawdowns.
```

### Kelly-adjusted qty
```
kelly_usdt = portfolio_value × f_quarter
qty = kelly_usdt / entry_price

Constraints:
  f_quarter capped at max_kelly_fraction (default 0.05 = 5% of portfolio per trade)
  kelly_usdt >= min_position_usdt (existing guard)
  kelly_usdt <= max_position_usdt (existing guard)
```

### Παράδειγμα
```
portfolio = $10,000
win_rate = 0.55, avg_win = $120, avg_loss = $80
b = 120/80 = 1.5
f* = (0.55 × 1.5 - 0.45) / 1.5 = (0.825 - 0.45) / 1.5 = 0.25
f_quarter = 0.25 / 4 = 0.0625 → capped at 5% → $500 per trade
```

## Tasks

### 6.1 — `kelly_sizing.py`
```python
@dataclass
class KellyStats:
    symbol: str
    strategy_id: str
    direction: str
    win_rate: float
    avg_win_usdt: float
    avg_loss_usdt: float
    n_trades: int
    f_full: float           # classical Kelly fraction
    f_quarter: float        # quarter Kelly (safe)
    confidence: str         # "HIGH" (n>30) / "MEDIUM" (n>10) / "LOW" (<10)

class KellySizer:
    def __init__(self, db_path: str, max_kelly_fraction: float = 0.05)
    
    def get_stats(self, symbol: str, strategy_id: str, direction: str) -> KellyStats | None
        """Query signals.db for historical stats. None if <5 trades."""
    
    def get_kelly_usdt(
        self, symbol: str, strategy_id: str, direction: str,
        portfolio_value: float
    ) -> float | None
        """Returns Kelly-sized USDT amount, or None if insufficient history."""
    
    def refresh_cache(self) -> None
        """Re-query DB. Called every N minutes."""
```

### 6.2 — Integration με risk_manager.py
- Νέο flag: `use_kelly_sizing: bool = False`
- Αν True: `kelly_usdt = kelly_sizer.get_kelly_usdt(...)` → αντικαθιστά base qty
- Αν `None` (ανεπαρκή ιστορικό) → fallback στο standard sizing
- Kelly fraction capped: `min(f_quarter, max_kelly_fraction)`
- ⚠️ security-reviewer MANDATORY

### 6.3 — Combination με vol-targeting (Phase A)
Τελική sizing order-of-operations (ενσωματώνεται στο Phase E):
```
base_usdt = kelly_usdt if use_kelly else fixed_usdt
size = base_usdt / entry_price
     × m_vol(σ_t)            # GARCH Phase A
     × f(p_meta)             # Meta Phase B
     × regime_factor         # HMM Phase C
     × corr_factor           # Correlation Phase 4
size = max(size × entry_price, min_position_usdt) / entry_price
```

### 6.4 — Stats dashboard
- Per (symbol, strategy, direction): win_rate, avg_win, avg_loss, f*, f_quarter, n_trades, confidence
- Εμφανίζεται στο UI (Phase 7)

### 6.5 — Tests
- Unit: f* formula correct για known inputs
- Unit: f_quarter = f*/4, capped at max_kelly_fraction
- Unit: <5 trades → None → fallback sizing
- Unit: negative f* (losing strategy) → 0 (no position)

## Οπτικοποίηση (Phase 7 input)
- **Kelly stats table:** ανά (symbol, direction) — win%, avg_win, avg_loss, f_quarter, confidence
- **Kelly fraction gauge:** f_quarter vs max_kelly_fraction
- **Comparison chart:** Kelly sizing vs fixed sizing (bar chart)

## Files touched
- `kelly_sizing.py` (νέο)
- `risk_manager.py` (integrate — ⚠️ security-review)

## Acceptance criteria
- f* < 0 (losing strategy) → treated as 0 (no position recommended)
- f_quarter ≤ max_kelly_fraction always
- <5 trades → None → fallback (no crash)
- Kelly OFF → byte-identical behaviour to before
- Security-reviewer PASS, pytest green
