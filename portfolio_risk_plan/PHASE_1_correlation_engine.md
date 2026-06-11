# Phase 1 — Correlation Engine

**Ρόλος:** Υπολογισμός rolling pairwise correlation μεταξύ assets, cached με TTL,
ώστε ο risk manager να ξέρει αν ανοίγει θέση σε asset που κινείται μαζί με άλλο.

## Math

```
r_ij = Cov(R_i, R_j) / (σ_i · σ_j)

Όπου:
  R_i = log returns του asset i τελευταίων N bars (default N=30)
  r_ij ∈ [-1, +1]
  |r_ij| > 0.7 → υψηλή συσχέτιση (threshold configurable)
```

Η **correlation matrix** Σ είναι N×N symmetric matrix.

## Tasks

### 1.1 — `correlation_engine.py`
```python
class CorrelationEngine:
    def __init__(self, window: int = 30, ttl_seconds: float = 300.0)
    
    def update(self, symbol: str, returns: list[float]) -> None
        """Feed νέα returns (log returns από OHLCV)."""
    
    def get_correlation(self, sym_a: str, sym_b: str) -> float | None
        """Correlation μεταξύ δύο assets. None αν ανεπαρκή data."""
    
    def get_max_correlation_with_open(
        self, symbol: str, open_positions: list[str]
    ) -> float
        """Max |r| μεταξύ νέου asset και ΟΛΩΝ των open positions."""
    
    def get_matrix(self) -> dict[tuple[str,str], float]
        """Ολόκληρη correlation matrix για UI heatmap."""
```

- **Cache με TTL:** Δεν υπολογίζει σε κάθε tick — μόνο αν πέρασαν > TTL δευτερόλεπτα.
- **Rolling window:** Κρατά τελευταία N log-returns ανά symbol (deque).
- **Min observations:** Αν symbol έχει <10 returns → επιστρέφει None (unsafe to compute).
- **Thread-safe:** `threading.Lock()` στα shared dicts.

### 1.2 — Feed από data_bridge
- Σε κάθε νέα bar (tick από BybitBridge/yfinance), `CorrelationEngine.update()` με log return
- Log return: `ln(close_t / close_{t-1})`
- Τρέχει στο data thread (μη blocking)

### 1.3 — Tests
- Unit: correlation(A, A) = 1.0
- Unit: correlation(A, -A) ≈ -1.0 (αντίθετα returns)
- Unit: TTL cache — δεν recomputes πριν περάσει TTL
- Unit: None αν <10 observations

## Files touched
- `correlation_engine.py` (νέο)
- `data_bridge.py` (feed returns on new bar — minor addition)

## Acceptance criteria
- `get_correlation("BTC", "ETH")` επιστρέφει float ∈ [-1, 1] με 30+ bars
- Cache TTL λειτουργεί (δεν recomputes κάθε δευτερόλεπτο)
- pytest baseline green
