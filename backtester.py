"""
backtester.py
=============
Provides BacktestEngine: a lightweight rule-based backtester that replays
entry signals over historical OHLCV data and computes basic performance metrics
(net P&L, win-rate, profit factor).

The 'Signal' column must be a boolean array already produced by the engine's
chart / waterfall worker before this class is called.
"""

import pandas as pd


class BacktestEngine:
    """Replay entry signals over a price DataFrame and compute performance stats."""

    @staticmethod
    def run(df: pd.DataFrame, direction: str,
            tp_pct: float, sl_pct: float,
            initial_balance: float = 1000) -> dict:
        """
        Simulate trades on *df* using the pre-computed 'Signal' column.

        Parameters
        ----------
        df               : DataFrame with 'Signal' (bool), 'Close', and 'Time'.
        direction        : 'BULLISH' (long) or 'BEARISH' (short).
        tp_pct           : Take-profit as a percentage (e.g. 2.0 means 2 %).
        sl_pct           : Stop-loss as a percentage  (e.g. 1.0 means 1 %).
        initial_balance  : Starting account balance in account currency.

        Returns a dict with: status, final_balance, net_pl, win_rate,
        total_trades, and profit_factor.
        """
        balance       = initial_balance
        trades        = []
        in_position   = False
        entry_price   = 0.0
        pnl_val       = 0.0   # always initialised so the reference is never unbound

        tp_multiplier = tp_pct / 100
        sl_multiplier = sl_pct / 100

        for i in range(len(df)):
            # Open a new position on the signal candle; skip to the next bar.
            if df["Signal"].iloc[i] and not in_position:
                in_position = True
                entry_price = df["Close"].iloc[i]
                continue

            if in_position:
                current_price = df["Close"].iloc[i]

                if direction == "BULLISH":
                    pnl_pct = (current_price - entry_price) / entry_price
                else:
                    pnl_pct = (entry_price - current_price) / entry_price

                exit_trade = False
                if pnl_pct >= tp_multiplier:
                    pnl_val    = balance * tp_multiplier
                    exit_trade = True
                elif pnl_pct <= -sl_multiplier:
                    pnl_val    = balance * (-sl_multiplier)
                    exit_trade = True

                if exit_trade:
                    balance += pnl_val
                    trades.append(pnl_val)
                    in_position = False

        if not trades:
            return {"status": "No Trades Found", "balance": initial_balance}

        wins   = [t for t in trades if t > 0]
        losses = [t for t in trades if t <= 0]

        win_rate      = (len(wins) / len(trades)) * 100
        net_pl        = balance - initial_balance
        profit_factor = abs(sum(wins) / sum(losses)) if losses else float("inf")

        return {
            "status":        "Success",
            "final_balance": round(balance, 2),
            "net_pl":        round(net_pl, 2),
            "win_rate":      round(win_rate, 2),
            "total_trades":  len(trades),
            "profit_factor": round(profit_factor, 2),
        }
