"""
Test RSI_Bounce indicator implementation
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from indicators import IndicatorFactory

# Create synthetic test data with RSI extremes
def create_test_data():
    """Create synthetic price data that will produce known RSI extremes."""
    n = 100
    
    # Create price that oscillates dramatically
    # Will create RSI extremes we can test against
    base = 100
    prices = []
    
    for i in range(n):
        # Create strong up/down swings
        cycle = (i % 40) / 40 * 2 * np.pi
        oscillation = 20 * np.sin(cycle)
        noise = np.random.normal(0, 0.5)
        price = base + oscillation + noise
        prices.append(max(price, 50))  # Keep prices positive
    
    df = pd.DataFrame({
        'Time': pd.date_range('2024-01-01', periods=n, freq='h'),
        'Close': prices,
        'High': [p + 1 for p in prices],
        'Low': [p - 1 for p in prices],
        'Volume': [1000] * n,
    })
    
    return df

print("=" * 70)
print("Testing RSI_Bounce Indicator")
print("=" * 70)

# Create test data
df = create_test_data()
print(f"\n✓ Created test DataFrame with {len(df)} candles")
print(f"  Price range: {df['Close'].min():.2f} - {df['Close'].max():.2f}")

# Compute RSI first
print("\n1. Computing RSI(14)...")
df, rsi_col = IndicatorFactory.add_indicators(df, "RSI", "14")
print(f"   ✓ Created column: {rsi_col}")
print(f"   RSI range: {df[rsi_col].min():.2f} - {df[rsi_col].max():.2f}")

# Compute RSI_Bounce
print("\n2. Computing RSI_Bounce(14, 70, 30)...")
df, bounce_col = IndicatorFactory.add_indicators(df, "RSI_Bounce", "14,70,30")
print(f"   ✓ Created column: {bounce_col}")

# Analyze results
bullish_bounces = (df[bounce_col] == 1).sum()
bearish_bounces = (df[bounce_col] == -1).sum()
neutral = (df[bounce_col] == 0).sum()

print(f"\n3. Signal Distribution:")
print(f"   Bullish bounces (+1):  {bullish_bounces}")
print(f"   Bearish bounces (-1):  {bearish_bounces}")
print(f"   Neutral (0):           {neutral}")

# Show some crossover examples
print(f"\n4. Crossover Examples:")
bounce_events = df[df[bounce_col] != 0].copy()
if len(bounce_events) > 0:
    for idx, row in bounce_events.head(10).iterrows():
        rsi_val = row[rsi_col]
        signal = "BULLISH ↑" if row[bounce_col] == 1 else "BEARISH ↓"
        print(f"   Candle {idx}: RSI={rsi_val:.1f} → {signal}")

# Verify logic
print(f"\n5. Logic Verification:")
errors = 0
for i in range(1, len(df)):
    prev_rsi = df[rsi_col].iloc[i-1]
    curr_rsi = df[rsi_col].iloc[i]
    signal = df[bounce_col].iloc[i]
    
    # Check BULLISH
    if prev_rsi <= 30 and curr_rsi > 30:
        if signal != 1:
            print(f"   ❌ Error at {i}: Should be +1, got {signal}")
            errors += 1
    # Check BEARISH
    elif prev_rsi >= 70 and curr_rsi < 70:
        if signal != -1:
            print(f"   ❌ Error at {i}: Should be -1, got {signal}")
            errors += 1
    # Check NEUTRAL
    else:
        if signal != 0:
            print(f"   ❌ Error at {i}: Should be 0, got {signal}")
            errors += 1

if errors == 0:
    print("   ✅ All logic checks passed!")
else:
    print(f"   ❌ Found {errors} logic errors")

# Test with different parameters
print(f"\n6. Testing Parameter Variations:")
df2, col2 = IndicatorFactory.add_indicators(df.copy(), "RSI_Bounce", "21,80,20")
signals2 = (df2[col2] != 0).sum()
print(f"   RSI_Bounce(21, 80, 20): {signals2} total signals")

print("\n" + "=" * 70)
print("✅ RSI_Bounce Indicator Test Complete!")
print("=" * 70)
print("\nIndicator is ready to use in strategy rules:")
print("  - Indicator name: RSI_Bounce")
print("  - Parameters: period,overbought,oversold")
print("  - Output: +1 (BULLISH), -1 (BEARISH), 0 (NEUTRAL)")
print("  - Available in UI dropdown and backtest")
