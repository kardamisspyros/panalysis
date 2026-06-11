"""
Demo: RSI_SMA Custom Indicator
==============================
Shows how to use the new RSI_SMA indicator which calculates
a Simple Moving Average applied to the Relative Strength Index (RSI).

Independent Periods:
  - rsi_period: lookback for base RSI calculation (default: 14)
  - sma_period: lookback for SMA smoothing of RSI (default: 21)

Usage:
  df, rsi_sma_col = IndicatorFactory.add_indicators(df, "RSI_SMA", "14,21")
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # repo root
import app_paths  # noqa: F401  — installs source-package paths for standalone run

import pandas as pd
import numpy as np
from indicators import IndicatorFactory


def create_sample_data(n_candles: int = 100) -> pd.DataFrame:
    """Generate sample OHLCV data for demonstration."""
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=n_candles, freq="1h")

    # Generate realistic price movement
    close_prices = 100 + np.cumsum(np.random.randn(n_candles) * 0.5)
    high_prices = close_prices + np.abs(np.random.randn(n_candles) * 0.3)
    low_prices = close_prices - np.abs(np.random.randn(n_candles) * 0.3)
    open_prices = np.roll(close_prices, 1)
    open_prices[0] = 100
    volume = np.random.randint(1000, 5000, n_candles)

    df = pd.DataFrame({
        'Date': dates,
        'Open': open_prices,
        'High': high_prices,
        'Low': low_prices,
        'Close': close_prices,
        'Volume': volume
    })

    return df


def main():
    """Demonstrate the RSI_SMA indicator with different parameter combinations."""

    print("=" * 70)
    print("RSI_SMA INDICATOR DEMONSTRATION")
    print("=" * 70)

    # Create sample data
    df = create_sample_data(n_candles=150)
    print(f"\n[OK] Created sample data with {len(df)} candles")
    print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"  Close price range: {df['Close'].min():.2f} to {df['Close'].max():.2f}")

    # Example 1: Default parameters (RSI_14, SMA_21)
    print("\n" + "-" * 70)
    print("EXAMPLE 1: Default Parameters (RSI_14, SMA_21)")
    print("-" * 70)
    df, rsi_sma_col = IndicatorFactory.add_indicators(df, "RSI_SMA", "")
    print(f"[OK] Added indicator: {rsi_sma_col}")
    print(f"\nLast 5 values:")
    print(df[["Date", "Close", "RSI_14", rsi_sma_col]].tail(5))

    # Example 2: Custom parameters (RSI_10, SMA_14)
    print("\n" + "-" * 70)
    print("EXAMPLE 2: Custom Parameters (RSI_10, SMA_14)")
    print("-" * 70)
    df, custom_col = IndicatorFactory.add_indicators(df, "RSI_SMA", "10,14")
    print(f"[OK] Added indicator: {custom_col}")
    print(f"\nLast 5 values:")
    print(df[["Date", "Close", "RSI_10", custom_col]].tail(5))

    # Example 3: Fast RSI + Slow SMA (RSI_7, SMA_30)
    print("\n" + "-" * 70)
    print("EXAMPLE 3: Fast RSI + Slow SMA (RSI_7, SMA_30)")
    print("-" * 70)
    df, fast_col = IndicatorFactory.add_indicators(df, "RSI_SMA", "7,30")
    print(f"[OK] Added indicator: {fast_col}")
    print(f"\nLast 5 values:")
    print(df[["Date", "Close", "RSI_7", fast_col]].tail(5))

    # Display final DataFrame structure
    print("\n" + "-" * 70)
    print("FINAL DATAFRAME STRUCTURE")
    print("-" * 70)
    print(f"Total columns: {len(df.columns)}")
    print(f"Columns: {', '.join(df.columns.tolist())}")
    print(f"\nDataFrame shape: {df.shape}")
    print(f"\nFirst 3 rows (last 6 columns):")
    print(df.iloc[:3, -6:])

    # Statistics on the indicators
    print("\n" + "-" * 70)
    print("INDICATOR STATISTICS")
    print("-" * 70)
    for col in [rsi_sma_col, custom_col, fast_col]:
        valid_data = df[col].dropna()
        print(f"\n{col}:")
        print(f"  Valid values: {len(valid_data)} / {len(df)}")
        print(f"  Mean: {valid_data.mean():.2f}")
        print(f"  Min:  {valid_data.min():.2f}")
        print(f"  Max:  {valid_data.max():.2f}")
        print(f"  Std:  {valid_data.std():.2f}")

    print("\n" + "=" * 70)
    print("[OK] DEMONSTRATION COMPLETE")
    print("=" * 70)

    return df


if __name__ == "__main__":
    df_result = main()
