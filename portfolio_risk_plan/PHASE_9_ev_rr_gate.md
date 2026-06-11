# Phase 9 — EV Gate & Reward/Risk Gate (Pre-Trade Filters)

**Ρόλος:** Δύο pre-trade gates στο `risk_manager.evaluate()` που μπλοκάρουν trades
με αρνητικό expected value ή ανεπαρκές reward/risk ratio. Τρέχουν ΜΕΤΑ τους Circuit
Breakers (Phase 3) αλλά ΠΡΙΝ από το DRC/sizing.

## Gates

### Gate EV: Expected Value > 0
```
EV = p × avg_win_pct − (1−p) × avg_loss_pct

Αν EV ≤ 0 → REJECT
Αν EV > 0 → proceed
```
- `p` = win_rate από signals.db (τελευταίες N trades, ίδιο symbol+strategy+direction)
- `avg_win_pct` = μέσο % κέρδος νικηφόρων trades
- `avg_loss_pct` = μέσο % ζημιά ηττημένων trades
- Fallback αν ανεπαρκές ιστορικό (< 5 trades): **skip gate, allow** (permissive default)
- Cache: ανανεώνεται κάθε 60 λεπτά

### Gate RR: Reward/Risk Ratio ≥ 2:1
```
rr_ratio = tp_distance / sl_distance

Αν rr_ratio < min_rr_ratio → REJECT
Αν rr_ratio ≥ min_rr_ratio → proceed
```
- `tp_distance = abs(tp_price - entry_price)`
- `sl_distance = abs(entry_price - sl_price)`
- Default: `min_rr_ratio = 2.0` (target ≥ 2:1)
- Αν TP ή SL απουσιάζουν: skip gate (cannot compute)

## Tasks

### 9.1 — `ev_rr_gate.py`
```python
@dataclass
class EVStats:
    symbol: str
    strategy_id: str
    direction: str
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    ev: float           # = p*avg_win - (1-p)*avg_loss
    n_trades: int
    sufficient: bool    # False if n_trades < 5

@dataclass
class EVRRConfig:
    use_ev_gate: bool = True
    use_rr_gate: bool = True
    min_rr_ratio: float = 2.0
    min_trades_for_ev: int = 5      # below this → skip EV gate
    ev_cache_ttl_sec: int = 3600    # 1 hour

class EVRRGate:
    def __init__(self, db_path: str, cfg: EVRRConfig)

    def check_ev(
        self, symbol: str, strategy_id: str, direction: str
    ) -> tuple[bool, str]
        """Returns (ok, reason). ok=False → REJECT. ok=True if insufficient history."""

    def check_rr(
        self, entry_price: float, tp_price: float | None, sl_price: float | None
    ) -> tuple[bool, str]
        """Returns (ok, reason). ok=True if TP/SL absent (cannot compute)."""

    def get_ev_stats(
        self, symbol: str, strategy_id: str, direction: str
    ) -> EVStats | None
        """For UI display."""
```

### 9.2 — Integration με risk_manager.py
- Νέα βήματα στο `RiskManager.evaluate()` (μετά CB, πριν DRC):
  - Step: `ev_rr_gate.check_ev()` → REJECT αν EV ≤ 0
  - Step: `ev_rr_gate.check_rr()` → REJECT αν RR < 2:1
- `RiskConfig` αποκτά `EVRRConfig` sub-config
- `TradeProposal` αποκτά πεδία: `ev: float | None`, `rr_ratio: float | None`
- ⚠️ security-reviewer MANDATORY

### 9.3 — Tests
- Unit: EV > 0 → allow; EV = 0 → block; EV < 0 → block
- Unit: < 5 trades → skip EV gate (allow)
- Unit: RR = 3.0 → allow; RR = 1.5 → block; RR = 2.0 → allow (boundary)
- Unit: TP absent → skip RR gate (allow)
- Unit: both gates OFF → byte-identical behaviour

### 9.4 — UI display (Phase 7 input)
- Στο signal table: στήλη "EV" (color-coded: πράσινο > 1%, κίτρινο 0-1%, κόκκινο ≤ 0%)
- Στο signal table: στήλη "R/R" (πράσινο ≥ 2, κόκκινο < 2)
- Στο Risk panel: toggle "EV Gate" + toggle "R/R Gate" + `min_rr_ratio` input

## Files touched
- `ev_rr_gate.py` (νέο)
- `risk_manager.py` (integrate — ⚠️ security-review)
- `ui_builder.py` (EV + RR columns, toggles)

## Acceptance criteria
- EV check uses signals.db historical data per (symbol, strategy, direction)
- EV ≤ 0 → REJECT; insufficient history → allow (never blocks new assets)
- RR < 2.0 → REJECT; missing TP/SL → allow
- Both gates OFF → no behaviour change
- Security-reviewer PASS, pytest green
