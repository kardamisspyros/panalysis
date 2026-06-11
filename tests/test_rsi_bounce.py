"""
Verification of RSI_Bounce state machine.
Run with:  python test_rsi_bounce.py

Checks:
  1. RSI crosses above 30 (from below)  → state becomes +1 (BULL)
  2. State holds +1 until RSI dips back below 30 (reset to 0)
  3. RSI crosses below 70 (from above)  → state becomes -1 (BEAR)
  4. State holds -1 until RSI rises back above 70 (reset to 0)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from indicators import IndicatorFactory

# ---------------------------------------------------------------------------
# Deterministic price series that forces RSI through both extremes
# ---------------------------------------------------------------------------
# 30 flat warmup candles → 10 big drops (RSI below 30) →
# 10 big rises (RSI crosses above 30: BULL) →
# 10 more rises (RSI climbs above 70) →
# 10 drops (RSI crosses below 70: BEAR) →
# 5 mild drops (state holds BEAR)
np.random.seed(0)
price = 100.0
closes = []

for _ in range(30):                      # warmup
    price += np.random.uniform(-0.1, 0.1)
    closes.append(price)
for _ in range(10):                      # A: push RSI below 30
    price -= 2.5
    closes.append(price)
for _ in range(10):                      # B: bounce above 30 → BULL
    price += 3.0
    closes.append(price)
for _ in range(10):                      # C: push RSI above 70
    price += 2.8
    closes.append(price)
for _ in range(10):                      # D: drop below 70 → BEAR
    price -= 2.0
    closes.append(price)
for _ in range(5):                       # E: hold BEAR state
    price -= 0.5
    closes.append(price)

df = pd.DataFrame({
    "Time":   pd.date_range("2024-01-01", periods=len(closes), freq="15min"),
    "Open":   closes,
    "High":   [c + 0.5 for c in closes],
    "Low":    [c - 0.5 for c in closes],
    "Close":  closes,
    "Volume": 1000,
})

# ---------------------------------------------------------------------------
# Run indicators
# ---------------------------------------------------------------------------
df, rsi_col    = IndicatorFactory.add_indicators(df, "RSI", "14")
df, bounce_col = IndicatorFactory.add_indicators(df, "RSI_Bounce", "14,70,30")

# ---------------------------------------------------------------------------
# Candle-by-candle printout (skip NaN warmup rows)
# ---------------------------------------------------------------------------
print(f"\n{'#':>3}  {'RSI':>7}  {'Bounce':>7}  State")
print("-" * 45)

prev_bounce = None
errors = 0
sim_state = 0  # manual re-simulation for cross-check

for i in df.index:
    rsi    = df.at[i, rsi_col]
    bounce = df.at[i, bounce_col]
    if pd.isna(rsi):
        continue

    # Manual state simulation (mirrors indicators.py logic exactly)
    if i == 0:
        sim_state = 0
    else:
        prev_rsi = df.at[i - 1, rsi_col]
        if sim_state != 1 and prev_rsi <= 30 and rsi > 30:
            sim_state = 1
        elif sim_state == 1 and rsi <= 30:
            sim_state = 0
        elif sim_state != -1 and prev_rsi >= 70 and rsi < 70:
            sim_state = -1
        elif sim_state == -1 and rsi >= 70:
            sim_state = 0

    if bounce != sim_state:
        errors += 1
        mismatch = f"  ❌ expected {sim_state}"
    else:
        mismatch = ""

    label  = {1.0: "BULL [+1]", -1.0: "BEAR [-1]", 0.0: "neutral [0]"}.get(bounce, "?")
    change = " <-- CHANGE" if bounce != prev_bounce and prev_bounce is not None else ""
    print(f"{i:>3}  {rsi:>7.2f}  {int(bounce):>7}  {label}{change}{mismatch}")
    prev_bounce = bounce

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 45)
if errors == 0:
    print("PASS - state machine matches expected logic on all candles.")
else:
    print(f"FAIL - {errors} candle(s) did not match expected state.")

print("\nExpected transitions in this test series:")
print("  Segment A->B : RSI crosses above 30  -> BULL [+1]")
print("  Segment C->D : RSI crosses below 70  -> BEAR [-1]")
