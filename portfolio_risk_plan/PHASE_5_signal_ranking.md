# Phase 5 — Signal Ranking & Capital Allocator

**Ρόλος:** Όταν υπάρχουν πολλά ταυτόχρονα σήματα, να επιλέγει τα καλύτερα και
να κατανέμει το διαθέσιμο κεφάλαιο ορθολογικά — όχι first-come-first-served.

## Math

### Signal Score
```
score = p_meta × P_trend × (σ_target / σ_t) × w_winrate

Όπου:
  p_meta    = win probability (Meta-Labeling, Phase B)
  P_trend   = regime trend probability (HMM, Phase C)
  σ_target/σ_t = inverse vol multiplier (GARCH, Phase A) — higher vol → lower score
  w_winrate = min(win_rate / 0.5, 1.0) — from backtest stats

score ∈ [0, 1]  (all components ∈ [0,1])
```

Αν κάποιο component απουσιάζει (model OFF) → αντικαθίσταται με 1.0 (neutral).

### Capital Allocation Modes

**Mode 1: Score-Proportional (default)**
```
allocation_i = available_capital × (score_i / Σ score_j)
```

**Mode 2: Equal Weight**
```
allocation_i = available_capital / N_signals
```

**Mode 3: Vol-Parity**
```
allocation_i ∝ 1/σ_i   (inverse volatility weighting)
allocation_i = available_capital × (1/σ_i) / Σ(1/σ_j)
```

**Mode 4: R Optimizer (async)**
```
allocation = portfolio_optimization.json weights (από robust_optimizer.R)
```

## Tasks

### 5.1 — `signal_scorer.py`
```python
@dataclass
class ScoredSignal:
    symbol: str
    direction: str
    raw_signal: SignalEvent
    p_meta: float           # από ML pipeline
    p_trend: float          # από HMM regime
    inv_vol: float          # σ_target / σ_t
    w_winrate: float        # από backtest stats
    score: float            # composite
    rank: int               # 1 = best

class SignalScorer:
    def score(self, signal: SignalEvent, context: dict) -> ScoredSignal
    def rank(self, signals: list[SignalEvent]) -> list[ScoredSignal]
        """Ranks signals by composite score, highest first."""
```

### 5.2 — `capital_allocator.py`
```python
class AllocationMode(enum.Enum):
    SCORE_PROPORTIONAL = "score"
    EQUAL_WEIGHT = "equal"
    VOL_PARITY = "vol_parity"
    R_OPTIMIZER = "r_optimizer"

class CapitalAllocator:
    def allocate(
        self,
        ranked_signals: list[ScoredSignal],
        available_capital: float,
        portfolio: PortfolioState,
        mode: AllocationMode,
        max_signals: int = 5,        # top-N only
        min_allocation: float = 50,  # min USDT per trade
    ) -> dict[str, float]            # symbol → allocated_usdt
```

### 5.3 — Win rate feed
- `signals.db` έχει historical trade outcomes
- Query: `SELECT direction, COUNT(*), AVG(outcome) FROM signals WHERE symbol=? AND strategy=?`
- Cached per (symbol, strategy) με TTL=1hour

### 5.4 — Integration με engine / scanner
- Scanner συλλέγει όλα τα σήματα → `SignalScorer.rank()` → top-N
- `CapitalAllocator.allocate()` → allocated_usdt per signal
- `risk_manager.evaluate()` receives `allocated_usdt` → overrides base qty
- `max_signals` configurable (default 5)

### 5.5 — Tests
- Unit: 3 signals, score-proportional → allocations sum = available_capital
- Unit: signal with score=0 → allocation=0
- Unit: min_allocation floor respected
- Unit: all modes produce non-negative allocations summing to ≤ available_capital

## Οπτικοποίηση (Phase 7 input)
- **Signal Ranking panel:** ranked table με score, p_meta, P_trend, inv_vol per signal
- **Capital allocation pie chart:** live donut chart — ποιο % πάει σε ποιο signal
- **"Rank" column** στο signal table

## Files touched
- `signal_scorer.py` (νέο)
- `capital_allocator.py` (νέο)
- `engine.py` (integrate scorer/allocator in scanner path)
- `signal_consumer.py` (pass allocated_usdt — ⚠️ security-review)

## Acceptance criteria
- Score-proportional: allocations proportional to scores (±1% floating point)
- top-N=3 με 5 signals → μόνο 3 trades εκτελούνται
- Missing ML model → score component = 1.0 (neutral, no penalty)
- pytest green, security-reviewer PASS
