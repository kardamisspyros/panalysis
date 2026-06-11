# Phase 3 — Circuit Breakers & Portfolio Guards

**Ρόλος:** Προστατεύει το portfolio από καταστροφικές απώλειες.
Τρέχει ΩΣ ΠΡΩΤΟ GATE στον `risk_manager.evaluate()` — πριν από οποιοδήποτε
DRC/meta/regime sizing.

> ⚠️ **Post-equity-migration note:** Τα CB-1, CB-2, CB-6 διαβάζουν P&L/trade history
> από **local DB** (`trading_state.db` / `signals.db`), ΟΧΙ από Bybit API.

## Circuit Breakers

### CB-1: Daily Loss Limit
```
Αν (daily_realized_loss / portfolio_value) > max_daily_loss_pct
→ REJECT όλα τα νέα signals για το υπόλοιπο της ημέρας
```
- Default: `max_daily_loss_pct = 0.02` (**2% NAV**)
- Reset: midnight UTC αυτόματα
- **Configurable από UI** (slider)
- Telegram alert: `"⚠️ Daily loss limit −{X:.1f}% hit — trading paused for today"`

### CB-2: Max Drawdown from Peak — REDUCE (όχι block)
```
Αν drawdown_from_peak_pct > max_drawdown_pct:
→ ΔΕΝ REJECT — μειώνει position sizes κατά 50%
→ Telegram alert "🚨 Max drawdown {X:.1f}% — position sizes halved"
```
- Default: `max_drawdown_pct = 0.10` (**10% NAV**)
- Συμπεριφορά: `proposed_qty = proposed_qty × 0.50`
- Δεν reset αυτόματα — χρειάζεται manual reset από user
- Manual reset → επαναφορά full sizing

### CB-3: Concentration Limit per Symbol
```
Αν (exposure_i / portfolio_value) > max_concentration_pct
→ REJECT new signal για το ίδιο symbol
```
- Default: `max_concentration_pct = 0.20` (20% ανά symbol)

### CB-4: Total Exposure Limit
```
Αν (total_exposure / portfolio_value) > max_total_exposure_pct
→ REJECT (fully invested)
```
- Default: `max_total_exposure_pct = 0.90` (90%)
- Κρατά 10% liquidity buffer

### CB-5: Sector/Category Concentration
```
Αν (sector_exposure / portfolio_value) > max_sector_pct
→ REJECT
```
- Default: `max_sector_pct = 0.30` (30% ανά sector)
- Sectors: Tech, Finance, Energy, Healthcare, Commodities, Indices
- Asset classification: από strategy JSON `meta.sector` field

### CB-6: Losing Streak — REDUCE R (όχι block)
```
Αν consecutive_losses >= max_losing_streak:
→ ΔΕΝ REJECT — μειώνει risk_per_trade_pct σε streak_reduced_r_pct
→ Reset όταν κλείσει κερδοφόρο trade
```
- Default: `max_losing_streak = 3` (**3 διαδοχικές ζημιές**)
- Default: `streak_reduced_r_pct = 0.005` (**0.5% risk per trade**)
- Telegram alert: `"⚠️ 3 consecutive losses — R reduced to 0.5% until next win"`
- Πηγή δεδομένων: `signals.db` (τελευταίες N trades, lookback 7 ημέρες)

## Tasks

### 3.1 — `circuit_breaker.py`
```python
@dataclass
class CircuitBreakerConfig:
    enabled: bool = True
    # CB-1
    max_daily_loss_pct: float = 0.02
    # CB-2
    max_drawdown_pct: float = 0.10
    drawdown_size_reduction: float = 0.50     # multiply qty by this when CB-2 active
    # CB-3
    max_concentration_pct: float = 0.20
    # CB-4
    max_total_exposure_pct: float = 0.90
    # CB-5
    max_sector_pct: float = 0.30
    # CB-6
    max_losing_streak: int = 3
    streak_reduced_r_pct: float = 0.005

@dataclass
class CircuitBreakerResult:
    ok: bool                        # False → REJECT (CB-1/3/4/5)
    reason: str
    qty_multiplier: float = 1.0     # <1.0 when CB-2 active (size reduction)
    r_override: float | None = None # not-None when CB-6 active (R reduction)

class CircuitBreaker:
    def check(
        self,
        symbol: str,
        direction: str,
        proposed_exposure: float,
        portfolio: PortfolioState,
        cfg: CircuitBreakerConfig,
    ) -> CircuitBreakerResult
```

### 3.2 — Integration με risk_manager.py
- `RiskManager.evaluate()` → ΠΡΩΤΟ βήμα: `cb_result = circuit_breaker.check()`
- Αν `cb_result.ok == False` → `RiskOverride(action="REJECT", reason=cb_result.reason)`
- Αν `cb_result.qty_multiplier < 1.0` (CB-2) → εφαρμόζεται στο τελικό qty
- Αν `cb_result.r_override` (CB-6) → αντικαθιστά `cfg.risk_per_trade_pct` για αυτό το trade
- `RiskConfig` αποκτά `CircuitBreakerConfig` sub-config
- ⚠️ security-reviewer MANDATORY

### 3.3 — Telegram alerts (anti-spam: max 1/hour ανά CB)
- CB-1: `"⚠️ Daily loss −{X:.1f}% hit — trading paused for today"`
- CB-2: `"🚨 Max drawdown {X:.1f}% — position sizes halved"`
- CB-6: `"⚠️ {N} consecutive losses — R reduced to 0.5% until next win"`

### 3.4 — Manual reset UI (Risk panel)
- Button "Reset Daily Loss" → reset CB-1 counter
- Button "Acknowledge Max DD" → reset CB-2 size-reduction
- Button "Reset Streak" → reset CB-6 counter
- Status indicators: 🟢 OK / 🔴 ACTIVE ανά CB

### 3.5 — Tests
- Unit: CB-1 triggers at exactly 2.1% loss, clears at midnight
- Unit: CB-2 returns qty_multiplier=0.5 (not REJECT) at 10.1% DD
- Unit: CB-6 triggers at 3rd loss, returns r_override=0.005, resets after win
- Unit: all CBs OFF → same behaviour (qty_multiplier=1.0, r_override=None)
- Unit: CB-3 allows symbol below 20%, blocks above

## Οπτικοποίηση (Phase 7 input)
- **CB status panel:** κάθε CB με indicator (🟢 OK / 🔴 ACTIVE)
- **Daily loss progress bar:** 0% → 2% (fills red)
- **Max DD gauge:** current DD vs 10% limit
- **Total exposure bar:** amber >70%, red >90%
- **Streak counter:** "Consecutive losses: N / 3"

## Files touched
- `circuit_breaker.py` (νέο)
- `risk_manager.py` (integrate CB as first gate — ⚠️ security-review)
- `Telegram_notifier.py` (new alert types)
- `ui_builder.py` (CB status + reset buttons)

## Acceptance criteria
- CB-1: 2.1% daily loss → REJECT, 1.9% → proceed
- CB-2: 10.1% DD → qty halved (NOT blocked), persists until manual reset
- CB-6: 3rd loss → r_override=0.5%, resets after next winning trade
- All CBs independently togglable (default ON)
- Security-reviewer PASS, pytest green
