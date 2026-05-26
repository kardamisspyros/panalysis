"""
test_pnf_1box_reversal.py
=========================
Unit tests for PnFEngine 1-box reversal logic and the reversal-aware viewport
fix applied to build_pnf_figure().

Run:
    pytest test_pnf_1box_reversal.py -v
"""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from pnf_chart import PnFEngine, build_pnf_figure


# ── Helpers ───────────────────────────────────────────────────────────────────

def _zigzag_close_df(
    start: float = 100.0,
    amplitude: int = 5,
    n_cycles: int = 6,
    box_size: float = 1.0,
) -> pd.DataFrame:
    """
    Synthetic OHLCV with a sawtooth close-price series:
    rises 'amplitude' boxes, then falls 'amplitude' boxes, repeated n_cycles times.
    High = Low = Close so price_source='Close' and High/Low give identical results.
    """
    closes: list[float] = [start]
    price = start
    for _ in range(n_cycles):
        for _ in range(amplitude):
            price += box_size
            closes.append(price)
        for _ in range(amplitude):
            price -= box_size
            closes.append(price)

    n = len(closes)
    return pd.DataFrame(
        {
            "Open":   closes,
            "High":   closes,
            "Low":    closes,
            "Close":  closes,
            "Volume": [1000] * n,
            "Time":   pd.date_range("2020-01-01", periods=n, freq="1h"),
        }
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_1box_creates_more_columns_than_3box() -> None:
    """
    With the same noisy data, reversal=1 must produce strictly more P&F columns
    than reversal=3.

    Key insight: a clean amplitude-N zigzag produces the same number of columns
    regardless of reversal when amplitude > reversal — every direction change
    triggers exactly one column regardless of reversal size.  The difference only
    emerges when the oscillation contains counter-moves SMALLER than the reversal
    threshold.

    amplitude=2 boxes, reversal=3: the 2-box counter-move never reaches the
    3-box reversal threshold → the 3-box chart stays in one X column forever.
    amplitude=2 boxes, reversal=1: every 1-box counter-move triggers a new
    column → many columns.  This is the defining property of 1-box reversal —
    it captures minor retracements that coarser settings filter out.
    """
    df = _zigzag_close_df(amplitude=2, n_cycles=10)

    result_1 = PnFEngine(
        box_method="traditional", box_value=1.0, reversal=1, price_source="Close"
    ).build(df)
    result_3 = PnFEngine(
        box_method="traditional", box_value=1.0, reversal=3, price_source="Close"
    ).build(df)

    n1 = len(result_1["columns"])
    n3 = len(result_3["columns"])

    assert n1 > n3, (
        f"reversal=1 produced {n1} columns, reversal=3 produced {n3}. "
        "With a 2-box oscillation, reversal=3 should never trigger a column "
        "change (2 < 3 boxes), while reversal=1 should create many columns."
    )


def test_1box_same_column_rule() -> None:
    """
    When reversal=1 and the current segment holds exactly one box, a reversal
    must NOT increment col_num — the new segment stays in the same column.

    Sequence (Close): 100 → 101 → 102 → 103 → 104 → 103 → 104
    With box_size=1, reversal=1:

      Candles 0-4  : X col 0 fills [100, 101, 102, 103, 104]  — 5 boxes
      Candle 5=103 : reversal → O col 1, boxes=[103]           — 1 box
      Candle 6=104 : reversal from a 1-box O → same-col rule   → X stays in col 1

    Merged result: 2 distinct columns (col 0 and col 1), NOT 3.
    If the same-col rule were missing, col 2 would be created, giving 3 columns.
    """
    closes = [100.0, 101.0, 102.0, 103.0, 104.0, 103.0, 104.0]
    n = len(closes)
    df = pd.DataFrame(
        {
            "Open":   closes,
            "High":   closes,
            "Low":    closes,
            "Close":  closes,
            "Volume": [1000] * n,
            "Time":   pd.date_range("2020-01-01", periods=n, freq="1h"),
        }
    )

    result = PnFEngine(
        box_method="traditional", box_value=1.0, reversal=1, price_source="Close"
    ).build(df)

    n_cols = len(result["columns"])
    assert n_cols == 2, (
        f"Expected 2 merged columns (same-col rule applied), got {n_cols}. "
        "The 1-box same-column rule should prevent col_num from incrementing "
        "when the reversed column contained only 1 box."
    )


def test_viewport_scales_with_reversal() -> None:
    """
    build_pnf_figure() must initialise the Plotly x-axis viewport to a width
    that scales inversely with the reversal parameter.

    Formula:  viewport_cols = 50 * ceil(3 / reversal)
      reversal=1  →  150 columns initially visible
      reversal=2  →  100 columns initially visible
      reversal=3  →   50 columns initially visible (unchanged baseline)
      reversal=5  →   50 columns initially visible

    Part A: verify the formula arithmetic directly.
    Part B: verify that build_pnf_figure() sets x_range accordingly when the
            result dict carries a 'reversal' key (requires the fix to build()).
    """
    # Part A — formula math (independent of application code)
    cases = {1: 150, 2: 100, 3: 50, 5: 50}
    for rev, expected in cases.items():
        computed = 50 * math.ceil(3.0 / max(1, rev))
        assert computed == expected, (
            f"reversal={rev}: formula gives {computed}, expected {expected}."
        )

    # Part B — behavioral test of build_pnf_figure (tests the fix)
    df = _zigzag_close_df(amplitude=5, n_cycles=100)   # ~201 columns with rev=1
    result = PnFEngine(
        box_method="traditional", box_value=1.0, reversal=1, price_source="Close"
    ).build(df)

    all_x = result["bull_x"] + result["bear_x"]
    n_cols = max(all_x) if all_x else 0

    if n_cols > 150:   # only meaningful when the dataset is large enough
        fig = build_pnf_figure(result)
        x_range = fig.layout.xaxis.range

        assert x_range is not None, (
            "x_range should be set in build_pnf_figure() when columns exist."
        )
        expected_left = float(max(0, n_cols - 150))
        assert x_range[0] == pytest.approx(expected_left), (
            f"With reversal=1 and {n_cols} columns the viewport left edge should "
            f"be {expected_left}, got {x_range[0]}. "
            "Did you add 'reversal' to the build() result dict and update "
            "build_pnf_figure() to use it?"
        )
