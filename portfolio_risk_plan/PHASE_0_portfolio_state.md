# Phase 0 — Portfolio State Tracker (PREREQUISITE)

**Γιατί πρώτα:** Κάθε άλλη phase χρειάζεται γνώση των ανοιχτών θέσεων σε real-time.
Χωρίς κεντρικό registry, δεν μπορείς να υπολογίσεις VaR, correlation exposure, ή DD.

## Τι χρειαζόμαστε

Ένα thread-safe module που ξέρει ανά πάσα στιγμή:
- Ποιες θέσεις είναι ανοιχτές (symbol, direction, size, entry_price, entry_time)
- Τρέχουσα αξία κάθε θέσης (unrealized P&L)
- Συνολικό portfolio value (capital + unrealized P&L)
- Συνολικό exposure ανά asset και direction

## Tasks

### 0.1 — `portfolio_state.py`
Νέο module:
```python
@dataclass
class OpenPosition:
    symbol: str
    direction: str        # "BUY" | "SELL"
    qty: float
    entry_price: float
    current_price: float
    entry_time: datetime
    strategy_id: str
    unrealized_pnl: float   # computed property
    exposure_usdt: float     # qty * current_price

class PortfolioState:
    """Thread-safe registry of all open positions."""
    def update_position(self, pos: OpenPosition) -> None
    def close_position(self, symbol: str, direction: str) -> None
    def get_all_positions(self) -> list[OpenPosition]
    def get_total_exposure(self) -> float          # sum of all |exposure_usdt|
    def get_portfolio_value(self) -> float          # capital + sum(unrealized_pnl)
    def get_exposure_by_symbol(self) -> dict[str, float]
    def get_daily_pnl(self) -> float               # realized + unrealized since open
    def get_drawdown_pct(self) -> float            # (peak_value - current) / peak_value
```

### 0.2 — Feed από trading_state.db / paper_trading_state.db
- `PortfolioState` διαβάζει initial state από SQLite on startup
- `signal_consumer.py` / `order_manager.py` ενημερώνουν on fill/close
- Τιμές ενημερώνονται από tick data (data_bridge)

### 0.3 — Peak tracking για DD calculation
- `peak_value` κρατιέται σε memory (reset on new session or configurable)
- `drawdown_pct = (peak - current) / peak`
- `daily_open_value` reset κάθε μέρα (midnight UTC)

### 0.4 — Tests
- Unit tests για P&L calculation, exposure aggregation, DD tracking
- Mock positions, verify arithmetic

## Files touched
- `portfolio_state.py` (νέο)
- `signal_consumer.py` (feed PortfolioState on fill — security-review trigger ⚠️)
- `order_manager.py` (feed PortfolioState on close — security-review trigger ⚠️)

## Acceptance criteria
- `PortfolioState.get_drawdown_pct()` επιστρέφει σωστό % σε unit tests
- Thread-safe: concurrent reads/writes δεν προκαλούν race condition
- Missing DB → empty state (silent skip, δεν crashάρει)
- pytest baseline green, security-reviewer PASS
