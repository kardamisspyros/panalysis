# RSI_Bounce Quick Reference Card

## What It Does
Detects RSI crossovers at extremes:
- **+1**: RSI crosses UP from oversold (bounces off 30)
- **-1**: RSI crosses DOWN from overbought (bounces off 70)
- **0**: No crossover (neutral)

## Quick Usage

### In Strategy Rules
```
Indicator:   RSI_Bounce
Parameters:  14,70,30
Operator:    ==
Value:       1 (for bull) or -1 (for bear)
Logic:       AND / OR
```

### Copy-Paste Examples

**Bullish only:**
```
Indicator: RSI_Bounce
Parameters: 14,70,30
Operator: ==
Value: 1
```

**Bearish only:**
```
Indicator: RSI_Bounce
Parameters: 14,70,30
Operator: ==
Value: -1
```

**Conservative (fewer signals):**
```
Indicator: RSI_Bounce
Parameters: 14,80,20
```

**Aggressive (more signals):**
```
Indicator: RSI_Bounce
Parameters: 14,65,35
```

**Fast RSI (scalping):**
```
Indicator: RSI_Bounce
Parameters: 7,70,30
```

## Parameters Explained

| Param | Default | What It Is |
|-------|---------|-----------|
| period | 14 | RSI lookback (5=fast, 21=slow) |
| overbought | 70 | Level for bearish bounces |
| oversold | 30 | Level for bullish bounces |

## How to Read Signals

```
Price Chart                RSI Chart              Signal
────────────              ──────────             ──────
                          100 ┬
Price peaks              74 ├──●                 (overbought)
                          70 ├──┘
Price starts down        ╔════╔══ ← Price turns
                          68 │░░ ← RSI drops
RSI crosses below 70     55 │░░
                          │░░ ← BEARISH BOUNCE (-1)
                          40 │
                          │
                          30 ┤╗ ← BULLISH BOUNCE (+1)
                          ├──╚ ← RSI rises
Price rises               32 │░░
                          50 │░░
Price continues up        ├──●
                         100
```

## Combining with Other Rules

### With Trend (Recommended)
```
RSI_Bounce == 1      [OR]
ADX > 20             [AND]
Price > SMA200
```

### With Momentum
```
RSI_Bounce == 1      [AND]
MACD > 0             [AND]
Price > MA50
```

### Conservative Reversal
```
RSI_Bounce == -1     [AND]
Price above MA200    [AND]
Volume > MA Volume
```

## Commonly Used Values

| Strategy | Parameters | Use Case |
|----------|-----------|----------|
| Trend Following | 14,70,30 | General purpose |
| Conservative | 14,80,20 | Fewer false signals |
| Scalping | 7,70,30 | Fast/intraday |
| Sensitive | 14,65,35 | More entries |
| Swing Trading | 21,70,30 | Longer timeframes |

## What NOT to Do

❌ Use only RSI_Bounce without confirmation  
❌ Set extreme levels (50,50) - too many signals  
❌ Use on timeframes < 5min without testing  
❌ Ignore other indicators/risk management  

## What TO Do

✅ Combine with trend confirmation (ADX, MA)  
✅ Test parameters in backtest before live  
✅ Use appropriate timeframe for strategy  
✅ Set proper stop loss & take profit  
✅ Manage position sizing  

## Testing Checklist

Before using in live trading:

- [ ] Added indicator to strategy
- [ ] Set parameters (or use default 14,70,30)
- [ ] Tested in visual backtest
- [ ] Compared with different timeframes
- [ ] Tried parameter variations
- [ ] Confirmed with other indicators
- [ ] Ready for paper trading first

## Troubleshooting

**Q: No signals appearing?**
A: Check RSI actually reaches the levels (70/30). Try aggressive params (14,65,35).

**Q: Too many signals?**
A: Use conservative params (14,80,20) or add confirmation rules.

**Q: Signals too late?**
A: Use shorter RSI period (7 or 14 instead of 21).

**Q: Too many false signals?**
A: Add ADX > 20 or trend confirmation.

## Key Points

- RSI_Bounce only fires when RSI **crosses** the level
- Works on any timeframe (1m to W)
- Combines easily with AND/OR logic
- Customizable parameters for different markets
- Output: +1 (BULLISH), -1 (BEARISH), 0 (NEUTRAL)
- Available in dropdown: "RSI_Bounce"

## Document References

- **Full Guide**: RSI_BOUNCE_GUIDE.md
- **Implementation**: RSI_BOUNCE_IMPLEMENTATION.md
- **Tests**: test_rsi_bounce.py

