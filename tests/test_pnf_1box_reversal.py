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


def test_absolute_grid_alignment() -> None:
    """
    Absolute Grid Alignment: every box level must be a strict integer multiple
    of box_size, regardless of how 'off-grid' the input prices are.

    With box_size=3.0 the legal grid is {..., 60.0, 63.0, 66.0, 69.0, 72.0, ...}.
    Float-arithmetic noise > 1e-9 from a clean multiple is a regression.
    """
    closes = [67.2, 73.8, 64.5, 70.1, 62.0, 68.5, 71.7, 65.9]
    n = len(closes)
    df = pd.DataFrame(
        {
            "Open":   closes,
            "High":   closes,
            "Low":    closes,
            "Close":  closes,
            "Volume": [1000] * n,
            "Time":   pd.date_range("2024-01-01", periods=n, freq="1h"),
        }
    )
    box = 3.0
    result = PnFEngine(
        box_method="traditional", box_value=box, reversal=1, price_source="Close"
    ).build(df)

    all_levels: set[float] = set()
    for col in result["columns"]:
        for b in col["boxes"]:
            all_levels.add(b)

    assert all_levels, "No box levels produced — dataset should generate columns."

    for level in all_levels:
        ratio   = level / box
        nearest = round(ratio)
        assert abs(ratio - nearest) < 1e-9, (
            f"Level {level!r} is not a strict multiple of box_size={box} "
            f"(ratio = {ratio}). Absolute grid alignment broken."
        )


def test_grid_aware_directional_snap() -> None:
    """
    Snap correctness — both directions use floor (traditional P&F convention):

      - High = 75.5, bs=3 → floor → 75.0  (box [75, 78) is filled; 78.0 is NOT)
      - Low  = 64.5, bs=3 → floor → 63.0  (box [63, 66) is filled; 60.0 is NOT)

    An O at 63 means "price was in the [63, 66) range" — this IS correct because
    64.5 is inside [63, 66).  The old ceil-based _snap_low was non-standard: it
    would emit 66.0, meaning the [66, 69) box, even though price never entered it.
    """
    df = pd.DataFrame(
        {
            "Open":   [75.0, 75.0],
            "High":   [75.5, 75.0],     # H=75.5 → floor → 75.0; 78.0 must NOT appear
            "Low":    [70.0, 64.5],     # L=64.5 → floor → 63.0; 60.0 must NOT appear
            "Close":  [75.0, 65.0],
            "Volume": [1000, 1000],
            "Time":   pd.date_range("2024-01-01", periods=2, freq="1h"),
        }
    )
    result = PnFEngine(
        box_method="traditional", box_value=3.0, reversal=3, price_source="High/Low"
    ).build(df)

    all_levels = {b for c in result["columns"] for b in c["boxes"]}
    assert 78.0 not in all_levels, (
        "78.0 box was emitted but high=75.5 never reached it — "
        "snap_high should floor to 75.0 (box [75, 78) is filled, not [78, 81))."
    )
    assert 60.0 not in all_levels, (
        "60.0 box was emitted but low=64.5 never entered the [60, 63) range — "
        "snap_low should floor to 63.0 (box [63, 66) is filled, not [60, 63))."
    )
    # The [63, 66) box SHOULD be present because 64.5 is inside it.
    assert 63.0 in all_levels, (
        "63.0 box is missing but low=64.5 IS in the [63, 66) range — "
        "floor snap should place the O at 63.0."
    )
