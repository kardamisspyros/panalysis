# Portfolio Risk Management — Master Plan

## Σκοπός
Αναβάθμιση του No-Code Quant Bot από single-trade risk manager σε **portfolio-level risk engine**,
ακολουθώντας πρακτικές institutional/hedge fund επιπέδου.

## Προαπαιτούμενο
Αυτό το plan εκτελείται ΜΕΤΑ την ολοκλήρωση των Quant Models (Phase 0→E) και του
UX-Performance pass. Τα quant model outputs (p_meta, P_trend, m_vol) χρησιμοποιούνται
άμεσα ως inputs στον portfolio risk engine.

---

## Αρχιτεκτονική (High-Level)

```
Live Positions (trading_state.db / paper_trading_state.db)
        │
        ▼
portfolio_state.py          ← κεντρικό registry θέσεων + P&L
        │
        ├──► correlation_engine.py   ← rolling correlations (Python, cached)
        │
        ├──► portfolio_var.py        ← parametric VaR/CVaR (Python, live)
        │
        ├──► circuit_breaker.py      ← DD limits, concentration, sector caps
        │
        ├──► kelly_sizing.py         ← Kelly criterion per (asset, strategy)
        │
        ├──► capital_allocator.py    ← ranks signals, distributes capital
        │
        └──► r_portfolio_bridge.py   ← εξάγει θέσεις → R, διαβάζει weights
                    │
                    ▼
        portfolio_analytics.R  (ήδη υπάρχει — επεκτείνεται)
        robust_optimizer.R     (ήδη υπάρχει — χρησιμοποιείται)
                    │
                    ▼
        portfolio_optimization.json  (νέο JSON bridge)
```

**Integration point:** `risk_manager.py` → `evaluate()` γίνεται **δύο φάσεων**:
1. Portfolio-level gate (circuit breakers, concentration, correlation)  → REJECT αν παραβιάζεται
2. Trade-level gate (ήδη υπάρχει: DRC, regime, meta, vol-targeting)   → sizing

---

## Phases Overview

| Phase | Τίτλος | Impact | Risk |
|-------|--------|--------|------|
| 0 | Portfolio State Tracker | HIGH | LOW |
| 1 | Correlation Engine | HIGH | MEDIUM |
| 2 | Portfolio VaR/CVaR (live) | HIGH | MEDIUM |
| 3 | Circuit Breakers | CRITICAL | MEDIUM |
| 4 | Correlation-Adjusted Sizing | HIGH | MEDIUM |
| 5 | Signal Ranking & Capital Allocator | HIGH | HIGH |
| 6 | Kelly Criterion Sizing | MEDIUM | MEDIUM |
| 7 | Portfolio Risk UI Dashboard | MEDIUM | LOW |
| 8 | R Bridge Enhancement (live positions → optimizer) | MEDIUM | LOW |

---

## 6 Design Rules (αντίστοιχα με quant_models_plan)

1. **Portfolio gate ΠΡΙΝ trade gate.** Το circuit breaker ελέγχει ΠΡΩΤΑ — αν το portfolio
   είναι σε DD limit, κανένα trade δεν περνά, ανεξαρτήτως πόσο δυνατό είναι το σήμα.

2. **Ένα correlation handler.** Η συσχέτιση αντιμετωπίζεται ΜΙΑ φορά (Phase 4) —
   δεν προστίθεται ξανά σε άλλα σημεία.

3. **Graded sizing, όχι hard blocks** (εκτός circuit breakers). Η συσχέτιση ΜΕΙΩΝΕΙ
   το size, δεν το μπλοκάρει εκτός από extreme cases.

4. **Fractional Kelly.** Χρησιμοποιούμε f*/4 (quarter Kelly) — ο πλήρης Kelly
   είναι επιθετικός και απαιτεί perfect estimation. Ασφαλέστερο.

5. **Flags default OFF.** Κάθε νέο feature (correlation sizing, circuit breaker,
   Kelly) έχει flag στο QuantConfig/RiskConfig. Default OFF = same behaviour.

6. **R για offline optimization, Python για live decisions.** Ο R optimizer
   τρέχει async (δεν μπλοκάρει σήματα). Python χρησιμοποιεί cached weights.

---

## JSON Bridges (νέα)

| Αρχείο | Python → R | R → Python | Περιεχόμενο |
|--------|-----------|-----------|------------|
| `live_positions.json` | ✅ | — | Ανοιχτές θέσεις, P&L, exposure |
| `portfolio_optimization.json` | — | ✅ | Optimal weights per asset |
| `portfolio_risk_state.json` | ✅ (write) | ✅ (read UI) | VaR, DD, correlation summary |

---

## Acceptance Criteria (συνολικά)

- Portfolio-level circuit breaker blocks signals ως ξεχωριστό gate ΠΡΙΝ τον DRC.
- Correlation-adjusted sizing μειώνει qty όταν υπάρχουν correlated open positions.
- Capital allocator κατανέμει ορθολογικά σε ≥2 ταυτόχρονα σήματα.
- Kelly sizing παράγει f* ∈ (0, 1] — ποτέ αρνητικό ή >1.
- pytest baseline παραμένει green. Security-reviewer PASS σε κάθε live-money file.
- UI dashboard εμφανίζει live: VaR %, DD %, exposure table, correlation heatmap.
- R optimizer τρέχει async — δεν μπλοκάρει signal path.
