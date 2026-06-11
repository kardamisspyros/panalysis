# Phase 4 — Correlation-Adjusted Position Sizing

**Ρόλος:** Μειώνει αυτόματα το size νέας θέσης όταν ο υποκείμενος κίνδυνος
είναι ήδη εκτεθειμένος μέσω άλλης θέσης (π.χ. BTC Long + ETH Long = same bet).

## Math

```
max_corr = max |r(new_symbol, open_position_i)| για κάθε i ∈ open positions

corr_factor = 1 - max_corr × corr_sensitivity
            = clamp(1 - max_corr × 0.5, 0.3, 1.0)

qty_adjusted = qty_base × corr_factor
```

**Παραδείγματα:**
- `max_corr = 0.9` (π.χ. ETH όταν BTC είναι ήδη ανοιχτό) → `factor = 1 - 0.9×0.5 = 0.55` → size /2
- `max_corr = 0.4` → `factor = 0.8` → ελαφρά μείωση
- `max_corr = 0.0` → `factor = 1.0` → καμία αλλαγή

**Γιατί `corr_sensitivity = 0.5` (και όχι 1.0):**
Με sensitivity=1.0, r=1.0 → size=0 (πλήρες block). Αυτό είναι υπερβολικό.
Με 0.5: r=1.0 → size × 0.5 (graded, αποφεύγεται starvation).
Configurable από UI.

## Tasks

### 4.1 — Integration στο `risk_manager.py`
Νέο βήμα στο `evaluate()` ΜΕΤΑ το circuit_breaker, ΠΡΙΝ το DRC:
```python
# Step X: Correlation-adjusted sizing
if cfg.use_correlation_sizing and portfolio is not None:
    max_corr = corr_engine.get_max_correlation_with_open(
        symbol, [p.symbol for p in portfolio.get_all_positions()]
    )
    if max_corr is not None:
        corr_factor = max(
            1.0 - max_corr * cfg.corr_sensitivity,
            cfg.corr_min_factor   # floor, default 0.3
        )
        qty_out = qty_out * corr_factor
        log(f"Correlation sizing [{symbol}]: max_corr={max_corr:.2f} → factor={corr_factor:.2f}")
```
⚠️ security-reviewer MANDATORY (risk_manager.py)

### 4.2 — `RiskConfig` additions
```python
use_correlation_sizing: bool = False   # default OFF
corr_sensitivity: float = 0.5         # 0→1: πόσο επηρεάζει
corr_min_factor: float = 0.3          # floor: ποτέ κάτω από 30% base size
corr_threshold: float = 0.7           # για logging/alert (informational)
```

### 4.3 — Direction awareness
- BTC Long vs BTC Short → correlation -1.0 → ΔΕΝ μειώνει (hedging, όχι doubling)
- Κρατά direction: αν opposite direction → skip correlation adjustment
```python
same_direction_positions = [p for p in open if p.direction == new_direction]
max_corr = corr_engine.get_max_correlation_with_open(symbol, same_direction_positions)
```

### 4.4 — Tests
- Unit: BTC Long open, ETH Long signal (corr=0.85) → size reduced
- Unit: BTC Long open, ETH Short signal (opposite) → no reduction
- Unit: corr=0.0 (unrelated asset) → factor=1.0 (no change)
- Unit: use_correlation_sizing=False → identical to pre-phase behaviour

## Οπτικοποίηση (Phase 7 input)
- **Correlation heatmap:** matrix visualization (Matplotlib, embedded in UI tab)
- **"Corr reduction" column** στο signal table: εμφανίζει factor αν < 1.0

## Files touched
- `risk_manager.py` (⚠️ security-review)
- `correlation_engine.py` (minor: expose direction-filtered query)

## Acceptance criteria
- Corr-adjusted qty ≤ base qty (ποτέ αύξηση)
- Factor floor 0.3 → ποτέ block λόγω correlation μόνο
- Opposite direction positions δεν επηρεάζουν sizing
- Security-reviewer PASS, pytest green
