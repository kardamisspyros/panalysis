# RSI Bounce Indicator - Complete Guide

## Overview

The **RSI_Bounce** indicator detects when RSI crosses overbought/oversold extremes:
- **+1 (BULLISH)**: RSI crosses above oversold level (default 30)
- **-1 (BEARISH)**: RSI crosses below overbought level (default 70)
- **0 (NEUTRAL)**: No crossover

---

## How It Works

### Concept
Traditional RSI extremes:
- **RSI > 70**: Overbought (reversal risk)
- **RSI < 30**: Oversold (bounce potential)

This indicator **detects the bounce**:

```
BEARISH (RSI Divergence):
  Time t-1: RSI = 72  (still overbought)
  Time t:   RSI = 68  (crossed below 70)
            → Output: -1 (BEARISH bounce detected)

BULLISH (RSI Recovery):
  Time t-1: RSI = 28  (still oversold)
  Time t:   RSI = 32  (crossed above 30)
            → Output: +1 (BULLISH bounce detected)
```

---

## Parameters

```
RSI_Bounce(period, overbought, oversold)
```

| Parameter | Default | Range | Meaning |
|-----------|---------|-------|---------|
| **period** | 14 | 5-50 | RSI calculation period |
| **overbought** | 70 | 50-100 | Level for BEARISH bounces |
| **oversold** | 30 | 0-50 | Level for BULLISH bounces |

### Example Configurations

**Conservative (less sensitive):**
```
RSI_Bounce(14, 80, 20)
- Only bounce when RSI exits extreme extremes
- Fewer signals, higher reliability
```

**Aggressive (more sensitive):**
```
RSI_Bounce(14, 65, 35)
- Bounces detected sooner
- More signals, may have more false positives
```

**Fast RSI (responsive):**
```
RSI_Bounce(7, 70, 30)
- Shorter period = faster RSI changes
- Good for scalping/intraday
```

---

## Usage in Waterfall System

### Setup in Strategy Rules

1. **Open Strategy Configuration**
2. **Add New Rule**
3. **Indicator**: Select "RSI_Bounce"
4. **Parameters**: `14,70,30` (or your custom values)
5. **Operator**: `==` (equals)
6. **Value**: `1` for BULLISH, `-1` for BEARISH
7. **Logic**: Combine with AND/OR

### Examples

#### Example 1: RSI Bounce BULLISH Only
```
Indicator: RSI_Bounce
Parameters: 14,70,30
Operator: ==
Value: 1
Logic: AND

This creates a rule:
"RSI crossed above 30 (from oversold)"
```

#### Example 2: RSI Bounce BEARISH Only
```
Indicator: RSI_Bounce
Parameters: 14,70,30
Operator: ==
Value: -1
Logic: AND

This creates a rule:
"RSI crossed below 70 (from overbought)"
```

#### Example 3: RSI Bounce + ADX Confirmation
```
Rule 1: RSI_Bounce == 1      [Bullish bounce]
Rule 2: ADX > 20              [Trend strength]
Combined with: AND

Only takes BULL signals when RSI bounces AND trend exists
```

---

## Output Values

| Value | Meaning | Trading Implication |
|-------|---------|-------------------|
| **+1** | RSI crossed above oversold | Potential BULL entry |
| **-1** | RSI crossed below overbought | Potential BEAR entry |
| **0** | No crossover this candle | Neutral (ignore) |

---

## Visual Example

```
RSI Chart with RSI_Bounce Overlay:

RSI
100 |
 80 |----●==== (Overbought)
 70 |    │    (Threshold)
 60 |    │
 50 |    ▼ ← Crossover detected (-1)
 40 |    │
 30 |    ●==== (Oversold)  
 20 |    ▲ ← Crossover detected (+1)
 10 |----

RSI_Bounce Signal:
 +1 |         ●
  0 |    ●         ●
 -1 |        ●
```

---

## Strategy Recommendations

### Trend Following (Use with trend indicators)
```
Entry BULL when:
  - RSI_Bounce == 1 (oversold bounce)
  - ADX > 20 (trend confirmed)
  - Price > SMA200 (above long-term support)
```

### Mean Reversion (Use with overbought/oversold)
```
Entry BEAR when:
  - RSI_Bounce == -1 (overbought rejection)
  - Price > MA50 (overextended)
```

### Gate Rules (Filter with RSI_Bounce)
```
Gate Rule:
  - RSI_Bounce == 1 AND/OR
  - Previous candle RSI < 30
```

---

## Comparison with Other RSI Indicators

| Indicator | What It Shows | Use Case |
|-----------|---------------|----------|
| **RSI** | Raw RSI value | Absolute overbought/oversold levels |
| **RSI_Bounce** | RSI crossover signal | Entry timing at reversals |
| **RSI > 70** (rule) | Static threshold | Static filtering |
| **RSI_Bounce == 1** (rule) | Dynamic crossover | Entry signal generation |

---

## Common Pitfalls

### ❌ DON'T

1. **Use on too many timeframes** - Causes conflicting signals
2. **Ignore confirmation indicators** - RSI bounces can be false
3. **Use extreme levels** (50/50, 80/20) - Too many signals
4. **Skip AND/OR logic** - Combine with trend/momentum rules

### ✅ DO

1. **Combine with trend confirmation** - ADX, moving averages
2. **Use on appropriate timeframes** - Align with your strategy
3. **Test on backtest** - Validate before live trading
4. **Use multiple timeframes** - MTF confirmation improves accuracy

---

## Testing & Optimization

### In Visual Backtest
1. Open Backtest UI
2. Add Rule: `RSI_Bounce == 1` (for BULL entries)
3. Run backtest with different parameters:
   - Period: 7, 14, 21
   - Levels: (60,40), (70,30), (80,20)
4. Compare win rates and returns

### Parameter Tuning Example
```
Conservative: RSI_Bounce(21, 80, 20)
Moderate:     RSI_Bounce(14, 70, 30)
Aggressive:   RSI_Bounce(7, 65, 35)

Run backtest on each and compare results
```

---

## Implementation Details

### How It's Calculated

```python
For each candle i:
  prev_RSI = RSI[i-1]
  curr_RSI = RSI[i]
  
  IF prev_RSI <= 30 AND curr_RSI > 30:
    output = +1  (BULLISH bounce)
  ELIF prev_RSI >= 70 AND curr_RSI < 70:
    output = -1  (BEARISH bounce)
  ELSE:
    output = 0   (No signal)
```

### Integration with Waterfall
- Computes RSI if not already present (auto-cached)
- Checks previous/current RSI crossover
- Returns +1/-1/0 signal
- Can be used in rules same as any other indicator

---

## FAQ

**Q: Why use RSI_Bounce instead of just RSI > 70 / < 30?**
A: RSI_Bounce catches the exact moment of reversal, giving better entry timing.

**Q: Can I use negative values in rules?**
A: Yes! Use `RSI_Bounce == -1` for bearish bounces.

**Q: What timeframe is best?**
A: Depends on your trading style. 1H+ for swing trading, 15m-1H for day trading.

**Q: Should I combine with other indicators?**
A: Yes! RSI bounces work better with confirmation (trend, volume, etc.).

**Q: Does it work with all assets?**
A: Yes, RSI is universal. Adjust levels for lower-volatility assets.

---

## Quick Start

```
Strategy Rule Example:
┌─────────────────────────────┐
│ Indicator:  RSI_Bounce      │
│ Parameters: 14,70,30        │
│ Operator:   ==              │
│ Value:      1               │
│ Logic:      AND             │
└─────────────────────────────┘

This will trigger on BULLISH RSI bounces.
Combine with other rules for confirmation.
```

