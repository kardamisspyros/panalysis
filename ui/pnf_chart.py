"""
pnf_chart.py
============
Point & Figure (P&F) charting module for No-Code Quant Bot v3.6.

Architecture — strictly decoupled layers:
  ┌─ Layer 1: PnFEngine ──────────────────────────────────────────────┐
  │  Pure math — zero UI or Plotly imports.                           │
  │  Safe to import directly into engine.py:                          │
  │      from pnf_chart import PnFEngine                              │
  └───────────────────────────────────────────────────────────────────┘
  ┌─ Layer 2: build_pnf_figure(result) → go.Figure ───────────────────┐
  │  Plotly rendering only — zero Streamlit code.                     │
  └───────────────────────────────────────────────────────────────────┘
  ┌─ Layer 3: main() — Streamlit UI ──────────────────────────────────┐
  │  Sidebar controls → data fetch → engine → chart render.          │
  └───────────────────────────────────────────────────────────────────┘

Standalone usage:
    streamlit run pnf_chart.py

Integration (multi-page Streamlit app):
    Remove the st.set_page_config() call inside main() to avoid conflict
    with the host app's page config, then call main() from your page file.
"""

import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
import app_paths  # noqa: F401  — installs source-package paths for standalone run
from constants import COLOR_BEAR, COLOR_BULL
from data_bridge import MarketDataBridge

_PNF_JSON_PATH = app_paths.PROJECT_ROOT / "pnf_signal.json"
_PNF_JSON_TMP  = app_paths.PROJECT_ROOT / "pnf_signal_temp.json"

# ─── Theme constants — mirror the bot's dark palette exactly ─────────────────
_BG_APP  = "#0d0d1a"   # plot/paper background
_BG_GRID = "#1e1e3a"   # gridlines and sidebar borders
_FG_TEXT = "#e0e0e0"   # primary text
_FG_DIM  = "#6c757d"   # secondary / muted labels


# ══════════════════════════════════════════════════════════════════════════════
#  LAYER 1 — P&F CALCULATION ENGINE
#  No UI imports — safe to `from pnf_chart import PnFEngine` in engine.py
# ══════════════════════════════════════════════════════════════════════════════

class PnFEngine:
    """
    Stateless Point & Figure calculator.

    Box-size methods
    ----------------
    'atr'         ATR(period) via Wilder's RMA; latest value → box size.
                  Matches the RMA used in indicators.py for consistency.
    'percentage'  box = last_close × pct / 100.
    'traditional' box = fixed numeric value supplied by the caller.

    High / Low logic
    ----------------
    Each candle is processed in two ordered steps:

      Step 1 — Attempt to extend the current column.
               High extends an X column; Low extends an O column.

      Step 2 — After updating the column extremity, test for reversal.

    Processing extension before reversal is the standard P&F convention: it
    ensures a single extreme candle can both extend and immediately reverse in
    the same iteration (e.g. a hammer candle that makes a new high then collapses
    reversal * box_size below it).

    Parameters
    ----------
    box_method : 'atr' | 'percentage' | 'traditional'
    box_value  : float
        atr         → ATR lookback period (int coerced), e.g. 14
        percentage  → % of last close price, e.g. 0.5 means 0.5 %
        traditional → fixed price delta, e.g. 100 for BTC
    reversal   : int — boxes required in the opposite direction to open a
                       new column (default 3)
    """

    def __init__(
        self,
        box_method: str = "atr",
        box_value: float = 14.0,
        reversal: int = 3,
        price_source: str = "High/Low",
    ) -> None:
        if box_method not in ("atr", "percentage", "traditional"):
            raise ValueError(
                f"box_method must be 'atr', 'percentage', or 'traditional'; "
                f"got {box_method!r}"
            )
        if price_source not in ("High/Low", "Close"):
            raise ValueError(
                f"price_source must be 'High/Low' or 'Close'; got {price_source!r}"
            )
        self.box_method    = box_method
        self.box_value     = float(box_value)
        self.reversal      = max(1, int(reversal))
        self.price_source  = price_source

    # ── Public helper ─────────────────────────────────────────────────────────

    def get_box_size(self, df: pd.DataFrame) -> float:
        """Return the computed box size without running the full algorithm."""
        if self.box_method == "atr":
            return self._atr_box(df, period=int(self.box_value))
        if self.box_method == "percentage":
            return self._pct_box(df, pct=self.box_value)
        return float(self.box_value)  # traditional

    # ── Box-size calculators ──────────────────────────────────────────────────

    @staticmethod
    def _atr_box(df: pd.DataFrame, period: int = 14) -> float:
        """
        Wilder's RMA-smoothed ATR.  Seeds with a plain SMA over the first
        `period` bars, then applies alpha = 1/period — identical to the RMA
        implementation in indicators.py so values are cross-module consistent.
        """
        h = df["High"].values.astype(float)
        l = df["Low"].values.astype(float)
        c = df["Close"].values.astype(float)
        n = len(c)

        if n < 2:
            return float(h[0] - l[0]) if n == 1 else 1.0

        # True Range: element-wise max of the three standard spans
        tr = np.maximum(
            h[1:] - l[1:],
            np.maximum(
                np.abs(h[1:] - c[:-1]),
                np.abs(l[1:] - c[:-1]),
            ),
        )

        if len(tr) == 0:
            return 1.0
        if len(tr) < period:
            return float(np.mean(tr))

        atr   = float(np.mean(tr[:period]))   # SMA seed
        alpha = 1.0 / period
        for v in tr[period:]:
            atr = alpha * float(v) + (1.0 - alpha) * atr

        return max(atr, 1e-10)

    @staticmethod
    def _pct_box(df: pd.DataFrame, pct: float = 1.0) -> float:
        """Return `pct`% of the last traded price (Close) as the box size."""
        ltp = float(df["Close"].iloc[-1])
        return max(ltp * pct / 100.0, 1e-10)

    # ── Price quantisation — Absolute Grid Alignment ──────────────────────────
    # Box levels are strict multiples of box_size measured from zero
    # ({..., -2·bs, -bs, 0, bs, 2·bs, ...}).  Directional snapping ensures a
    # box is only emitted when the price *fully crosses* the next grid multiple.

    @staticmethod
    def _snap_high(price: float, box_size: float) -> float:
        """
        FLOOR-quantise — use for HIGHS / bullish moves.

        Returns the highest grid level the price has actually reached going UP.
        If high = 75.5 with bs = 3.0 → 75.0 (78.0 was NOT reached).

        round(..., 10) before floor() corrects float-repr errors that would
        cause an exact multiple like 75.000000000001 to floor down to 72.
        """
        return math.floor(round(price / box_size, 10)) * box_size

    @staticmethod
    def _snap_low(price: float, box_size: float) -> float:
        """
        FLOOR-quantise — use for LOWS / bearish moves.

        Returns the lower boundary of the box the price is currently in going DOWN.
        If low = 64.5 with bs = 3.0 → 63.0 (the [63, 66) box was entered).

        Symmetric with _snap_high: both use floor so the box level represents
        the boundary of the box the price was actually IN, matching the
        traditional P&F convention used by StockCharts, TradingView, etc.

        round(..., 10) before floor() corrects float-repr errors that would
        cause an exact multiple like 63.000000000001 to floor down to 60.
        """
        return math.floor(round(price / box_size, 10)) * box_size

    # ── Core P&F algorithm ────────────────────────────────────────────────────

    def build(self, df: pd.DataFrame) -> dict:
        """
        Run the P&F algorithm over an OHLCV DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain ['Time', 'Open', 'High', 'Low', 'Close'] and at
            least 2 rows (as returned by MarketDataBridge.get_prices).

        Returns
        -------
        dict with the following keys:

        'box_size' : float
            The computed box size used for this run.

        'columns'  : list[dict]
            One entry per P&F column in chronological order.
            Each dict: {
                'type'  : 'X' or 'O',
                'col'   : int   (0-indexed column number),
                'boxes' : list[float]   (price levels, always ascending)
            }

        'bull_x'   : list[int]    column indices for every X marker
        'bull_y'   : list[float]  price levels for every X marker
        'bear_x'   : list[int]    column indices for every O marker
        'bear_y'   : list[float]  price levels for every O marker
        """
        if df is None or df.empty or len(df) < 2:
            return _empty_result()

        box_size  = self.get_box_size(df)
        # Absolute Grid Alignment: directional snaps to strict box_size multiples.
        snap_high = lambda p: PnFEngine._snap_high(p, box_size)   # floor — UP moves
        snap_low  = lambda p: PnFEngine._snap_low(p, box_size)    # ceil  — DOWN moves
        rev       = self.reversal

        highs     = df["High"].values.astype(float)
        lows      = df["Low"].values.astype(float)
        closes    = df["Close"].values.astype(float)
        use_close = (self.price_source == "Close")

        # ── Internal segment list ─────────────────────────────────────────────
        # Each open/reversal event appends one segment dict.
        # With the 1-box same-column rule, multiple segments may share a col_num.
        # Merging into final per-column dicts happens in the post-loop stage.
        segments     = []   # {"type", "col", "boxes"}
        seg_last_idx = []   # df-row index of last candle that touched each segment
        seg_open_idx = []   # df-row index of the candle that opened each segment

        col_type   = None
        col_num    = -1
        col_top    = 0.0
        col_bottom = 0.0
        _cur       = [0]    # mutable cell so closures can update current candle index

        # ── Box-level list builders ───────────────────────────────────────────

        def _up(lo: float, hi: float) -> list:
            """Ascending price levels from lo to hi (both inclusive)."""
            n = max(0, int(round((hi - lo) / box_size)))
            return [round(lo + i * box_size, 10) for i in range(n + 1)]

        def _down(hi: float, lo: float) -> list:
            """Descending price levels from hi to lo (both inclusive)."""
            n = max(0, int(round((hi - lo) / box_size)))
            return [round(hi - i * box_size, 10) for i in range(n + 1)]

        # ── Segment open / extend helpers ─────────────────────────────────────

        def open_x(bottom: float, top: float) -> None:
            nonlocal col_type, col_num, col_top, col_bottom
            col_type, col_num   = "X", col_num + 1
            col_bottom, col_top = bottom, top
            segments.append({"type": "X", "col": col_num, "boxes": _up(bottom, top)})
            seg_last_idx.append(_cur[0])
            seg_open_idx.append(_cur[0])

        def extend_x(new_top: float) -> None:
            nonlocal col_top
            segments[-1]["boxes"].extend(_up(col_top + box_size, new_top))
            col_top = new_top
            seg_last_idx[-1] = _cur[0]

        def open_o(top: float, bottom: float) -> None:
            nonlocal col_type, col_num, col_top, col_bottom
            col_type, col_num   = "O", col_num + 1
            col_top, col_bottom = top, bottom
            segments.append({"type": "O", "col": col_num, "boxes": _down(top, bottom)})
            seg_last_idx.append(_cur[0])
            seg_open_idx.append(_cur[0])

        def extend_o(new_bottom: float) -> None:
            nonlocal col_bottom
            segments[-1]["boxes"].extend(_down(col_bottom - box_size, new_bottom))
            col_bottom = new_bottom
            seg_last_idx[-1] = _cur[0]

        # ── Same-column helpers (1-box reversal: col_num stays unchanged) ─────

        def open_x_same_col(bottom: float, top: float) -> None:
            """Bullish reversal in the current col_num (1-box rule, no col increment)."""
            nonlocal col_type, col_top, col_bottom
            col_type            = "X"
            col_bottom, col_top = bottom, top
            segments.append({"type": "X", "col": col_num, "boxes": _up(bottom, top)})
            seg_last_idx.append(_cur[0])
            seg_open_idx.append(_cur[0])

        def open_o_same_col(top: float, bottom: float) -> None:
            """Bearish reversal in the current col_num (1-box rule, no col increment)."""
            nonlocal col_type, col_top, col_bottom
            col_type            = "O"
            col_top, col_bottom = top, bottom
            segments.append({"type": "O", "col": col_num, "boxes": _down(top, bottom)})
            seg_last_idx.append(_cur[0])
            seg_open_idx.append(_cur[0])

        # ── Initialise from first candle ──────────────────────────────────────
        # h0 = floor(high / bs)*bs — highest box the high was in going up.
        # l0 = floor(low  / bs)*bs — lowest  box the low  was in going down.
        # The first X column starts one box ABOVE l0 so it opens at the first
        # level the price genuinely "broke out" into, matching the traditional
        # P&F initialization convention.
        if use_close:
            h0 = snap_high(closes[0])
            l0 = snap_low(closes[0])
        else:
            h0 = snap_high(highs[0])
            l0 = snap_low(lows[0])

        if h0 > l0:
            # First candle has a tradeable range — X column starts one box above
            # the snapped low (the first level price has genuinely "risen into").
            open_x(l0 + box_size, h0)
        else:
            # Flat or Close-mode opening candle — seed a single-box X column.
            open_x(h0, h0)

        # ── Main processing loop ──────────────────────────────────────────────
        # Per-candle snapping uses the SAME box_size for both directions —
        # the directional helper just picks floor vs ceil.  If a future engine
        # variant computes box_size per-bar, pass the per-bar value here.
        for i in range(1, len(highs)):
            _cur[0] = i
            if use_close:
                hs = snap_high(closes[i])   # X-extension test against close
                ls = snap_low(closes[i])    # O-extension test against close
            else:
                hs = snap_high(highs[i])
                ls = snap_low(lows[i])

            if col_type == "X":
                # Step 1: try to extend the X column upward
                if hs >= col_top + box_size:
                    extend_x(hs)

                # Step 2: bearish reversal (tested against the updated col_top)
                if ls <= col_top - rev * box_size:
                    o_top    = col_top - box_size
                    o_bottom = ls
                    if o_top >= o_bottom:
                        if rev == 1 and len(segments[-1]["boxes"]) == 1:
                            open_o_same_col(o_top, o_bottom)
                        else:
                            open_o(o_top, o_bottom)

            else:  # col_type == "O"
                # Step 1: try to extend the O column downward
                if ls <= col_bottom - box_size:
                    extend_o(ls)

                # Step 2: bullish reversal (tested against the updated col_bottom)
                if hs >= col_bottom + rev * box_size:
                    x_bottom = col_bottom + box_size
                    x_top    = hs
                    if x_top >= x_bottom:
                        if rev == 1 and len(segments[-1]["boxes"]) == 1:
                            open_x_same_col(x_bottom, x_top)
                        else:
                            open_x(x_bottom, x_top)

        if not segments:
            return _empty_result()

        # ── Post-loop reconstruction ──────────────────────────────────────────

        # 1. Active / historical split — by SEGMENT INDEX, not by col_num.
        #    Only the very last segment is "active" (unconfirmed, rendered faded).
        #    All prior segments, even same-col ones, are locked history.
        hist_bull_x: list = []; hist_bull_y: list = []
        hist_bear_x: list = []; hist_bear_y: list = []
        act_bull_x:  list = []; act_bull_y:  list = []
        act_bear_x:  list = []; act_bear_y:  list = []

        for seg in segments[:-1]:
            cn = seg["col"]
            if seg["type"] == "X":
                for p in seg["boxes"]:
                    hist_bull_x.append(cn); hist_bull_y.append(p)
            else:
                for p in seg["boxes"]:
                    hist_bear_x.append(cn); hist_bear_y.append(p)

        act_seg = segments[-1]
        _acn    = act_seg["col"]
        if act_seg["type"] == "X":
            for p in act_seg["boxes"]:
                act_bull_x.append(_acn); act_bull_y.append(p)
        else:
            for p in act_seg["boxes"]:
                act_bear_x.append(_acn); act_bear_y.append(p)

        # 2. Merge segments by col_num → one dict per column for the UI/terminal.
        #    • boxes  : sorted union of all contributing segments' box levels
        #    • type   : derived from the LAST segment in the group (net direction)
        #    • last_idx: max candle index across all contributing segments
        #    • open_idx: first-seen candle index (unchanged after first segment)
        merged_cols:   list = []
        merged_last:   list = []
        merged_open:   list = []
        col_index_map: dict = {}   # col_num → index in merged_cols

        for s_idx, seg in enumerate(segments):
            cn = seg["col"]
            if cn not in col_index_map:
                col_index_map[cn] = len(merged_cols)
                merged_cols.append({
                    "type":  seg["type"],
                    "col":   cn,
                    "boxes": set(seg["boxes"]),
                })
                merged_last.append(seg_last_idx[s_idx])
                merged_open.append(seg_open_idx[s_idx])
            else:
                m = col_index_map[cn]
                merged_cols[m]["type"] = seg["type"]           # last segment wins
                merged_cols[m]["boxes"].update(seg["boxes"])
                merged_last[m] = max(merged_last[m], seg_last_idx[s_idx])

        final_columns = [
            {"type": m["type"], "col": m["col"], "boxes": sorted(m["boxes"])}
            for m in merged_cols
        ]

        # 3. Rebuild total bull / bear coordinate lists from segments.
        #    Per-segment type is preserved (X vs O colour stays correct in mixed cols).
        #    Deduplication avoids double-plotting the same (col, price) from same type.
        seen_bull: set = set(); seen_bear: set = set()
        bull_x: list = []; bull_y: list = []
        bear_x: list = []; bear_y: list = []

        for seg in segments:
            cn = seg["col"]
            if seg["type"] == "X":
                for p in seg["boxes"]:
                    if (cn, p) not in seen_bull:
                        seen_bull.add((cn, p))
                        bull_x.append(cn); bull_y.append(p)
            else:
                for p in seg["boxes"]:
                    if (cn, p) not in seen_bear:
                        seen_bear.add((cn, p))
                        bear_x.append(cn); bear_y.append(p)

        # 4. Timestamps — one per merged column, anchored to its first-open candle.
        time_col   = df["Time"] if "Time" in df.columns else None
        timestamps = (
            [time_col.iloc[i] for i in merged_open]
            if time_col is not None else []
        )

        # 5. Pattern recognition — 16 algorithmic P&F signals + 4 trendlines.
        #    Layer 1 stays pure math; markers and lines are returned as raw
        #    coordinate arrays for Layer 2 to render.
        patterns = self._detect_patterns(final_columns, box_size)

        # 6. Reversal price of the ACTIVE column — the exact box level the price
        #    must reach to open a NEW column in the opposite direction. Derived
        #    from the same loop variables (col_type / col_top / col_bottom,
        #    box_size, rev) that drove the reversal tests above, so it is always
        #    consistent with the engine's behaviour. Covers X and O, any
        #    box_method, rev==1, and single-box active columns.
        # next_box_price: the level price must reach in the SAME direction as the
        # active column to print one more box (column continuation), exactly one
        # box_size beyond the current extreme. Complements reversal_price (the
        # opposite-direction move).
        if col_type == "X":
            reversal_price = round(col_top - rev * box_size, 10)
            reversal_dir   = "down"
            active_extreme = col_top
            next_box_price = round(col_top + box_size, 10)
            next_box_dir   = "up"
        else:
            reversal_price = round(col_bottom + rev * box_size, 10)
            reversal_dir   = "up"
            active_extreme = col_bottom
            next_box_price = round(col_bottom - box_size, 10)
            next_box_dir   = "down"

        return {
            "box_size":          box_size,
            "reversal":          self.reversal,
            "reversal_price":    reversal_price,
            "reversal_dir":      reversal_dir,
            "next_box_price":    next_box_price,
            "next_box_dir":      next_box_dir,
            "active_col_type":   col_type,
            "active_extreme":    active_extreme,
            "columns":           final_columns,
            "bull_x":            bull_x,
            "bull_y":            bull_y,
            "bear_x":            bear_x,
            "bear_y":            bear_y,
            "col_last_idx":      merged_last,
            "timestamps":        timestamps,
            "active_col_num":    _acn,
            "hist_bull_x":       hist_bull_x,
            "hist_bull_y":       hist_bull_y,
            "hist_bear_x":       hist_bear_x,
            "hist_bear_y":       hist_bear_y,
            "act_bull_x":        act_bull_x,
            "act_bull_y":        act_bull_y,
            "act_bear_x":        act_bear_x,
            "act_bear_y":        act_bear_y,
            "pattern_markers_x": patterns["pattern_markers_x"],
            "pattern_markers_y": patterns["pattern_markers_y"],
            "pattern_labels":    patterns["pattern_labels"],
            "pattern_colors":    patterns["pattern_colors"],
            "trendlines":        patterns["trendlines"],
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  Pattern recognition — 16 algorithmic P&F signals
    # ══════════════════════════════════════════════════════════════════════════

    def _detect_patterns(self, columns: list, box_size: float) -> dict:
        """
        Detect the 16 canonical P&F signals (8 bullish, 8 bearish) plus the
        four 45°/135° trendlines on the merged-column sequence.

        Signals 1–6 (per direction) are column-relative comparisons evaluated
        in a single forward sweep.  Signals 7–8 are trendline breaches
        computed by `_compute_trendlines`.

        Returns
        -------
        dict with keys:
            pattern_markers_x : list[int]   col_num of each triggered signal
            pattern_markers_y : list[float] price of each triggered signal
            pattern_labels    : list[str]   specific signal name (1 of 16)
            pattern_colors    : list[str]   COLOR_BULL or COLOR_BEAR per marker
            trendlines        : list[dict]  {x0,y0,x1,y1,type,subtype}
        """
        markers_x:  list = []
        markers_y:  list = []
        labels:     list = []
        colors:     list = []
        trendlines: list = []

        n = len(columns)
        if n < 3 or box_size <= 0:
            return {
                "pattern_markers_x": markers_x,
                "pattern_markers_y": markers_y,
                "pattern_labels":    labels,
                "pattern_colors":    colors,
                "trendlines":        trendlines,
            }

        # Equality tolerance: since box prices are quantised to multiples of
        # box_size, anything within half a box is the same box.
        eps_eq = box_size * 0.5

        # Backward-search cap for Spread patterns (perf + locality).
        SPREAD_LOOKBACK = 30

        # ── Column accessors ──────────────────────────────────────────────
        def hi(idx: int) -> float:
            b = columns[idx]["boxes"]
            return b[-1] if b else 0.0
        def lo(idx: int) -> float:
            b = columns[idx]["boxes"]
            return b[0] if b else 0.0
        def ty(idx: int) -> str:
            return columns[idx]["type"]
        def cn(idx: int) -> int:
            return columns[idx]["col"]

        # Deduplication guard: same (col_num, label) must not appear twice.
        seen_patterns: set = set()

        def emit_bull(idx: int, price: float, label: str) -> None:
            key = (cn(idx), label)
            if key in seen_patterns:
                return
            seen_patterns.add(key)
            markers_x.append(cn(idx)); markers_y.append(price)
            labels.append(label);      colors.append(COLOR_BULL)

        def emit_bear(idx: int, price: float, label: str) -> None:
            key = (cn(idx), label)
            if key in seen_patterns:
                return
            seen_patterns.add(key)
            markers_x.append(cn(idx)); markers_y.append(price)
            labels.append(label);      colors.append(COLOR_BEAR)

        # ── Patterns 1–6 ──────────────────────────────────────────────────
        for i in range(2, n):
            cur = ty(i)

            # ─── BULLISH (current column is X) ───
            if cur == "X" and ty(i - 1) == "O" and ty(i - 2) == "X":
                h_im2 = hi(i - 2)

                # 1. Simple Bullish Buy (Double Top Breakout)
                if hi(i) > h_im2:
                    emit_bull(i, hi(i), "Simple Bullish Buy")

                # 2. Bullish Buy with Rising Bottom (4-col window)
                if i >= 3 and ty(i - 3) == "O":
                    if lo(i - 1) > lo(i - 3) and hi(i) > h_im2:
                        emit_bull(i, hi(i), "Bullish Buy with Rising Bottom")

                # 3, 4, 6 — 5-col patterns
                if i >= 4 and ty(i - 3) == "O" and ty(i - 4) == "X":
                    h_im4 = hi(i - 4)
                    l_im1, l_im3 = lo(i - 1), lo(i - 3)

                    # 3. Triple Top Breakout (equal X tops at i-4 and i-2)
                    if abs(h_im4 - h_im2) <= eps_eq and hi(i) > h_im2:
                        emit_bull(i, hi(i), "Triple Top Breakout")

                    # 4. Ascending Triple Top (strictly rising X tops)
                    if h_im2 > h_im4 and hi(i) > h_im2:
                        emit_bull(i, hi(i), "Ascending Triple Top")

                    # 6. Bullish Triangle Breakout (descending X highs +
                    #    ascending O lows + final breakout)
                    if h_im2 < h_im4 and l_im1 > l_im3 and hi(i) > h_im2:
                        emit_bull(i, hi(i), "Bullish Triangle Breakout")

                # 5. Spread Triple Top — backward search for two equal X highs
                #    separated by additional intermediate columns.
                if i >= 4:
                    lvl: float | None = None
                    j_found = k_found = -1
                    j_start = max(0, i - SPREAD_LOOKBACK)
                    for j in range(i - 2, j_start, -1):
                        if ty(j) != "X":
                            continue
                        for k in range(j - 2, j_start - 1, -1):
                            if k < 0:
                                break
                            if ty(k) != "X":
                                continue
                            if abs(hi(j) - hi(k)) <= eps_eq:
                                level = hi(j)
                                valid = True
                                for mid in range(k + 1, i):
                                    if mid == j:
                                        continue
                                    if ty(mid) == "X" and hi(mid) > level + eps_eq:
                                        valid = False
                                        break
                                if valid:
                                    lvl, j_found, k_found = level, j, k
                                    break
                        if lvl is not None:
                            break

                    if lvl is not None and hi(i) > lvl:
                        # Skip the trivial classic Triple Top arrangement
                        if not (j_found == i - 2 and k_found == i - 4):
                            emit_bull(i, hi(i), "Spread Triple Top")

            # ─── BEARISH (current column is O) ───
            if cur == "O" and ty(i - 1) == "X" and ty(i - 2) == "O":
                l_im2 = lo(i - 2)

                # 1. Simple Bearish Sell (Double Bottom Breakdown)
                if lo(i) < l_im2:
                    emit_bear(i, lo(i), "Simple Bearish Sell")

                # 2. Bearish Sell with Falling Top
                if i >= 3 and ty(i - 3) == "X":
                    if hi(i - 1) < hi(i - 3) and lo(i) < l_im2:
                        emit_bear(i, lo(i), "Bearish Sell with Falling Top")

                # 3, 4, 6 — 5-col patterns
                if i >= 4 and ty(i - 3) == "X" and ty(i - 4) == "O":
                    l_im4 = lo(i - 4)
                    h_im1, h_im3 = hi(i - 1), hi(i - 3)

                    if abs(l_im4 - l_im2) <= eps_eq and lo(i) < l_im2:
                        emit_bear(i, lo(i), "Triple Bottom Breakdown")

                    if l_im2 < l_im4 and lo(i) < l_im2:
                        emit_bear(i, lo(i), "Descending Triple Bottom")

                    # Bearish Triangle: ascending O lows + descending X highs + breakdown
                    if l_im2 > l_im4 and h_im1 < h_im3 and lo(i) < l_im2:
                        emit_bear(i, lo(i), "Bearish Triangle Breakdown")

                # 5. Spread Triple Bottom — backward search for two equal O lows
                if i >= 4:
                    lvl_b: float | None = None
                    j_found = k_found = -1
                    j_start = max(0, i - SPREAD_LOOKBACK)
                    for j in range(i - 2, j_start, -1):
                        if ty(j) != "O":
                            continue
                        for k in range(j - 2, j_start - 1, -1):
                            if k < 0:
                                break
                            if ty(k) != "O":
                                continue
                            if abs(lo(j) - lo(k)) <= eps_eq:
                                level = lo(j)
                                valid = True
                                for mid in range(k + 1, i):
                                    if mid == j:
                                        continue
                                    if ty(mid) == "O" and lo(mid) < level - eps_eq:
                                        valid = False
                                        break
                                if valid:
                                    lvl_b, j_found, k_found = level, j, k
                                    break
                        if lvl_b is not None:
                            break

                    if lvl_b is not None and lo(i) < lvl_b:
                        if not (j_found == i - 2 and k_found == i - 4):
                            emit_bear(i, lo(i), "Spread Triple Bottom")

        # ── Signals 7–8: 45° / 135° trendline breaches ────────────────────
        self._compute_trendlines(
            columns, box_size,
            markers_x, markers_y, labels, colors, trendlines,
        )

        # Stable sort by (col_num, label) — prevents UI flickering caused by
        # non-deterministic set iteration order across Python runs/renders.
        if markers_x:
            combined = sorted(
                zip(markers_x, markers_y, labels, colors),
                key=lambda t: (t[0], t[2]),
            )
            markers_x, markers_y, labels, colors = (
                list(col) for col in zip(*combined)
            )

        return {
            "pattern_markers_x": markers_x,
            "pattern_markers_y": markers_y,
            "pattern_labels":    labels,
            "pattern_colors":    colors,
            "trendlines":        trendlines,
        }

    def _compute_trendlines(
        self,
        columns: list,
        box_size: float,
        markers_x: list,
        markers_y: list,
        labels: list,
        colors: list,
        trendlines: list,
    ) -> None:
        """
        Compute up to four canonical P&F trendlines and detect their first
        breach.  Markers and lines are appended in-place.

        Lines:
          • bull_support     — 45° up,   anchored at the deepest O low
          • bear_resistance  — 135° dn,  anchored at the highest X high
          • bull_resistance  — 45° up,   one box above the X right of bull anchor
          • bear_support     — 135° dn,  one box below the O right of bear anchor

        Slope = ±box_size per +1 col_num.  col_nums are contiguous in the
        merged-column sequence, so visual gradient matches algebraic slope.
        """
        n = len(columns)
        if n < 3 or box_size <= 0:
            return

        def hi(i: int) -> float:
            b = columns[i]["boxes"]; return b[-1] if b else 0.0
        def lo(i: int) -> float:
            b = columns[i]["boxes"]; return b[0]  if b else 0.0
        def ty(i: int) -> str:
            return columns[i]["type"]
        def cn(i: int) -> int:
            return columns[i]["col"]

        # ── Locate the dominant pivots ────────────────────────────────────
        wall_o_idx: int | None = None; deepest_low  = float("inf")
        wall_x_idx: int | None = None; highest_high = float("-inf")
        for i in range(n):
            if ty(i) == "O" and lo(i) < deepest_low:
                deepest_low = lo(i); wall_o_idx = i
            elif ty(i) == "X" and hi(i) > highest_high:
                highest_high = hi(i); wall_x_idx = i

        def _emit_line(
            anchor_idx:      int,
            anchor_price:    float,
            slope_per_col:   float,        # +box_size (up) or -box_size (down)
            line_subtype:    str,
            line_color_type: str,          # 'bull' | 'bear' (for render color)
            check_type:      str,          # 'X' or 'O' — column type that can break
            check_dir:       int,          # +1 upward breach, -1 downward breach
            break_label:     str,
            break_color:     str,
        ) -> None:
            anchor_col_num = cn(anchor_idx)
            last_idx       = n - 1
            end_col_num    = cn(last_idx)
            end_val        = anchor_price + slope_per_col * (end_col_num - anchor_col_num)

            # Find first breach AFTER the anchor column
            for j in range(anchor_idx + 1, n):
                if ty(j) != check_type:
                    continue
                line_val_j = anchor_price + slope_per_col * (cn(j) - anchor_col_num)
                if check_dir > 0 and hi(j) > line_val_j:
                    markers_x.append(cn(j)); markers_y.append(hi(j))
                    labels.append(break_label); colors.append(break_color)
                    break
                if check_dir < 0 and lo(j) < line_val_j:
                    markers_x.append(cn(j)); markers_y.append(lo(j))
                    labels.append(break_label); colors.append(break_color)
                    break

            trendlines.append({
                "x0":      anchor_col_num,
                "y0":      anchor_price,
                "x1":      end_col_num,
                "y1":      end_val,
                "type":    line_color_type,
                "subtype": line_subtype,
            })

        # ─── Bullish Support Line (45° up from Wall of O) ─────────────────
        if wall_o_idx is not None and wall_o_idx < n - 1:
            _emit_line(
                anchor_idx=wall_o_idx,
                anchor_price=lo(wall_o_idx),
                slope_per_col=box_size,
                line_subtype="bull_support",
                line_color_type="bull",
                check_type="O",
                check_dir=-1,
                break_label="Bullish Support Line Break",
                break_color=COLOR_BEAR,            # break of bull support = bearish event
            )

        # ─── Bearish Resistance Line (135° down from Wall of X) ───────────
        if wall_x_idx is not None and wall_x_idx < n - 1:
            _emit_line(
                anchor_idx=wall_x_idx,
                anchor_price=hi(wall_x_idx),
                slope_per_col=-box_size,
                line_subtype="bear_resistance",
                line_color_type="bear",
                check_type="X",
                check_dir=+1,
                break_label="Bearish Resistance Line Break",
                break_color=COLOR_BULL,            # break of bear resistance = bullish event
            )

        # ─── Bullish Resistance Line (parallel upper bound of bull channel) ───
        if wall_o_idx is not None:
            anchor_x_idx: int | None = None
            for k in range(wall_o_idx + 1, n):
                if ty(k) == "X":
                    anchor_x_idx = k; break
            if anchor_x_idx is not None and anchor_x_idx < n - 1:
                _emit_line(
                    anchor_idx=anchor_x_idx,
                    anchor_price=hi(anchor_x_idx) + box_size,
                    slope_per_col=box_size,
                    line_subtype="bull_resistance",
                    line_color_type="bull",
                    check_type="X",
                    check_dir=+1,
                    break_label="Bullish Resistance Line Break",
                    break_color=COLOR_BULL,
                )

        # ─── Bearish Support Line (parallel lower bound of bear channel) ───
        if wall_x_idx is not None:
            anchor_o_idx: int | None = None
            for k in range(wall_x_idx + 1, n):
                if ty(k) == "O":
                    anchor_o_idx = k; break
            if anchor_o_idx is not None and anchor_o_idx < n - 1:
                _emit_line(
                    anchor_idx=anchor_o_idx,
                    anchor_price=lo(anchor_o_idx) - box_size,
                    slope_per_col=-box_size,
                    line_subtype="bear_support",
                    line_color_type="bear",
                    check_type="O",
                    check_dir=-1,
                    break_label="Bearish Support Line Break",
                    break_color=COLOR_BEAR,
                )


def _empty_result() -> dict:
    """Structurally valid PnFEngine.build() result with no data."""
    return {
        "box_size":          0.0,
        "reversal":          3,
        "reversal_price":    None,
        "reversal_dir":      None,
        "next_box_price":    None,
        "next_box_dir":      None,
        "active_col_type":   None,
        "active_extreme":    None,
        "columns":           [],
        "bull_x":            [],
        "bull_y":            [],
        "bear_x":            [],
        "bear_y":            [],
        "col_last_idx":      [],
        "timestamps":        [],
        "active_col_num":    -1,
        "hist_bull_x":       [],
        "hist_bull_y":       [],
        "hist_bear_x":       [],
        "hist_bear_y":       [],
        "act_bull_x":        [],
        "act_bull_y":        [],
        "act_bear_x":        [],
        "act_bear_y":        [],
        "pattern_markers_x": [],
        "pattern_markers_y": [],
        "pattern_labels":    [],
        "pattern_colors":    [],
        "trendlines":        [],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  LAYER 2b — MATPLOTLIB BLIT ENGINE  (desktop CustomTkinter embedding)
#  Import with:  from pnf_chart import PnFBlitManager
# ══════════════════════════════════════════════════════════════════════════════

class PnFBlitManager:
    """
    Blitting state machine for the desktop Matplotlib P&F canvas.

    Fast path — live ticks (no clf, no axis rebuild):
        ``blit_live()`` restores the cached static background, calls
        ``set_offsets()`` on the two active-column scatter artists, draws them
        with ``ax.draw_artist()``, then pushes only the axes bounding box to
        the screen with ``canvas.blit()``.  A full ``canvas.draw_idle()``
        (which re-rasterises every X/O math-text marker on the chart) is only
        needed when the buffer is stale.

    LOD path — pan / zoom interactions:
        ``hide_annotations()`` suppresses the Y-axis major gridlines and any
        registered text/annotation artists at interaction start, cutting the
        per-frame rasterisation cost.  ``show_annotations()`` restores them on
        mouse release.

    Resize safety:
        A ``draw_event`` hook marks the buffer stale on any external
        ``canvas.draw()`` (e.g. window resize, OS-driven repaint).
        ``capture_background()`` explicitly disconnects the hook, performs a
        clean hide → draw → copy → show → blit sequence, then reconnects —
        preventing recursive draw calls.
    """

    def __init__(self, ax: "object", canvas: "object") -> None:
        self._ax              = ax
        self._canvas          = canvas
        self._bg: "object | None"     = None
        self._scat_bull: "object | None" = None
        self._scat_bear: "object | None" = None
        self._text_artists: list       = []
        self._dynamic: list            = []   # per-tick artists (reversal line + label)
        self._cid_draw = canvas.mpl_connect("draw_event", self._on_draw)

    # ── Setup / teardown ──────────────────────────────────────────────────────

    def setup(
        self,
        scat_bull: "object",
        scat_bear: "object",
        text_artists: "list | None" = None,
        dynamic_artists: "list | None" = None,
    ) -> None:
        """Register active-column scatter artists and optional text/annotation objects.

        *dynamic_artists* are extra per-tick artists (e.g. the reversal line and
        its price label) that change with the active column. They are excluded
        from the cached background and redrawn on top each blit, exactly like the
        active-column scatters.
        """
        self._scat_bull    = scat_bull
        self._scat_bear    = scat_bear
        self._text_artists = list(text_artists or [])
        self._dynamic      = list(dynamic_artists or [])
        self._bg           = None

    def invalidate(self) -> None:
        """Mark the background buffer stale."""
        self._bg = None

    def disconnect(self) -> None:
        """Unbind the draw_event hook. Call before replacing the figure."""
        try:
            self._canvas.mpl_disconnect(self._cid_draw)
        except Exception:
            pass

    # ── Background capture ────────────────────────────────────────────────────

    def capture_background(self) -> None:
        """
        Capture a clean background buffer (without the active-column scatters).

        Sequence:
        1. Disconnect draw_event hook to prevent recursion.
        2. Hide active scatters so the background is clean.
        3. ``canvas.draw()`` — synchronous full render.
        4. ``copy_from_bbox(ax.bbox)`` — RGBA pixel buffer saved.
        5. Show scatters, blit them on top — screen shows complete chart.
        6. Reconnect hook.
        """
        if self._scat_bull is None:
            return
        try:
            self._canvas.mpl_disconnect(self._cid_draw)
            self._scat_bull.set_visible(False)
            self._scat_bear.set_visible(False)
            for art in self._dynamic:
                art.set_visible(False)
            self._canvas.draw()
            self._bg = self._canvas.copy_from_bbox(self._ax.bbox)
            self._scat_bull.set_visible(True)
            self._scat_bear.set_visible(True)
            for art in self._dynamic:
                art.set_visible(True)
            self._canvas.restore_region(self._bg)
            self._ax.draw_artist(self._scat_bull)
            self._ax.draw_artist(self._scat_bear)
            for art in self._dynamic:
                self._ax.draw_artist(art)
            self._canvas.blit(self._ax.bbox)
        except Exception:
            self._bg = None
        finally:
            self._cid_draw = self._canvas.mpl_connect("draw_event", self._on_draw)

    def _on_draw(self, event: "object") -> None:
        """Mark buffer stale on any external canvas.draw() (e.g. resize)."""
        if event is not None and getattr(event, "canvas", None) is not self._canvas:
            return
        self._bg = None

    # ── Fast live-tick blit ────────────────────────────────────────────────────

    def blit_live(
        self,
        bull_offsets: "object",   # np.ndarray shape (N, 2): col_x, price_y
        bear_offsets: "object",   # np.ndarray shape (N, 2)
    ) -> None:
        """
        Update the active column without a full redraw.
        Falls back to ``canvas.draw_idle()`` when the buffer is stale.

        Scatter offsets are always updated first so that even the draw_idle()
        fallback path (stale background, e.g. during pan/zoom) renders the
        current live price rather than the previous tick's positions.
        """
        # Update offsets unconditionally — ensures the draw_idle() fallback
        # below also reflects the current tick's data.
        if self._scat_bull is not None:
            self._scat_bull.set_offsets(bull_offsets)
        if self._scat_bear is not None:
            self._scat_bear.set_offsets(bear_offsets)
        if self._bg is None or self._scat_bull is None:
            self._canvas.draw_idle()
            return
        try:
            self._canvas.restore_region(self._bg)
            self._ax.draw_artist(self._scat_bull)
            self._ax.draw_artist(self._scat_bear)
            # Reversal line + label change with the active column — redraw on top.
            for art in self._dynamic:
                self._ax.draw_artist(art)
            self._canvas.blit(self._ax.bbox)
            self._canvas.flush_events()
        except Exception:
            self._bg = None
            self._canvas.draw_idle()

    # ── LOD culling (pan / zoom) ───────────────────────────────────────────────

    def hide_annotations(self) -> None:
        """
        LOD: suppress Y-axis major gridlines and any registered text artists
        at pan/scroll start.  Eliminates the most expensive rasterisation
        elements during the continuous-motion phase.
        """
        try:
            self._ax.yaxis.grid(False)
        except Exception:
            pass
        for art in self._text_artists:
            try:
                art.set_visible(False)
            except Exception:
                pass

    def show_annotations(self) -> None:
        """LOD restore: re-enable gridlines and text artists at interaction end."""
        try:
            self._ax.yaxis.grid(True, color="#dddddd", linewidth=0.5, linestyle="-")
        except Exception:
            pass
        for art in self._text_artists:
            try:
                art.set_visible(True)
            except Exception:
                pass
        self._bg = None   # background is now stale; will be recaptured explicitly


# ══════════════════════════════════════════════════════════════════════════════
#  LAYER 2 — PLOTLY RENDERING
#  No Streamlit imports — returns a go.Figure the caller can use anywhere.
# ══════════════════════════════════════════════════════════════════════════════

# ─── UI grouping for the 16 engine signals ────────────────────────────────
# The user toggles 8 group labels; each maps to one bullish + one bearish
# specific engine label.  Layer 2 filters markers and trendlines via this map.
PATTERN_GROUPS: list = [
    "Simple Breakout / Breakdown (Double Top/Bottom)",
    "Rising Bottom / Falling Top Breakout",
    "Triple Top / Bottom Breakout",
    "Ascending / Descending Triple Breakout",
    "Spread Triple Top / Bottom Breakout",
    "Triangle Breakout / Breakdown",
    "Resistance Line Break (Bullish/Bearish)",
    "Support Line Break (Bullish/Bearish)",
]

_PATTERN_GROUP_MAP: dict = {
    "Simple Bullish Buy":              PATTERN_GROUPS[0],
    "Simple Bearish Sell":             PATTERN_GROUPS[0],
    "Bullish Buy with Rising Bottom":  PATTERN_GROUPS[1],
    "Bearish Sell with Falling Top":   PATTERN_GROUPS[1],
    "Triple Top Breakout":             PATTERN_GROUPS[2],
    "Triple Bottom Breakdown":         PATTERN_GROUPS[2],
    "Ascending Triple Top":            PATTERN_GROUPS[3],
    "Descending Triple Bottom":        PATTERN_GROUPS[3],
    "Spread Triple Top":               PATTERN_GROUPS[4],
    "Spread Triple Bottom":            PATTERN_GROUPS[4],
    "Bullish Triangle Breakout":       PATTERN_GROUPS[5],
    "Bearish Triangle Breakdown":      PATTERN_GROUPS[5],
    "Bullish Resistance Line Break":   PATTERN_GROUPS[6],
    "Bearish Resistance Line Break":   PATTERN_GROUPS[6],
    "Bullish Support Line Break":      PATTERN_GROUPS[7],
    "Bearish Support Line Break":      PATTERN_GROUPS[7],
}


def build_pnf_figure(result: dict, title: str = "",
                     show_boxes: bool = False,
                     selected_pattern_groups: list | None = None) -> go.Figure:
    """
    Convert PnFEngine.build() output into a fully styled Plotly figure.

    Theme contract (matches No-Code Quant Bot v3.6):
      Background   #0d0d1a     X markers  COLOR_BULL  #28a745
      Grid lines   #1e1e3a     O markers  COLOR_BEAR  #dc3545
      Font         Arial-Bold

    Y-axis is placed on the right with dtick = box_size.  A multiplier is
    applied automatically so the axis never renders more than 50 gridlines
    regardless of the visible price range — this prevents performance issues
    on low box sizes (e.g. altcoins with ATR-based tiny boxes).

    Parameters
    ----------
    result : dict returned by PnFEngine.build()
    title  : optional string shown in the top-left of the chart
    show_boxes : deprecated — grid is always visible; parameter kept for API compatibility
    selected_pattern_groups : list of group labels (see PATTERN_GROUPS)
        whose member signals should be plotted as markers / trendlines.
        None ⇒ all groups visible.  Empty list ⇒ no pattern overlays.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    box_size = result["box_size"]
    bull_x   = result["bull_x"]
    bull_y   = result["bull_y"]
    bear_x   = result["bear_x"]
    bear_y   = result["bear_y"]

    # Pattern overlays default to ALL groups visible when caller omits the arg
    if selected_pattern_groups is None:
        active_groups: set = set(PATTERN_GROUPS)
    else:
        active_groups = set(selected_pattern_groups)

    fig = go.Figure()

    # ── X markers (bullish columns) — symbol glyphs sized to fit cells ────────
    # symbol="x-thin" draws a compact ✗-shape centred on (col, price); pixel
    # size 16 keeps it inside the 1×box_size square enforced by scaleanchor
    # even at the default 50-column viewport (~24 px per cell).
    if bull_x:
        fig.add_trace(go.Scattergl(
            x=bull_x,
            y=bull_y,
            mode="markers",
            marker=dict(
                symbol="x-thin",
                size=16,
                color=COLOR_BULL,
                line=dict(width=2.5, color=COLOR_BULL),
            ),
            name="X  (Bull)",
            hovertemplate=(
                "<b style='color:%s'>X</b>"
                "  Col: %%{x}"
                "  Price: %%{y:.6g}"
                "<extra></extra>" % COLOR_BULL
            ),
        ))

    # ── O markers (bearish columns) — open-circle glyph inside each cell ──────
    if bear_x:
        fig.add_trace(go.Scattergl(
            x=bear_x,
            y=bear_y,
            mode="markers",
            marker=dict(
                symbol="circle-open",
                size=14,
                color=COLOR_BEAR,
                line=dict(width=2.5, color=COLOR_BEAR),
            ),
            name="O  (Bear)",
            hovertemplate=(
                "<b style='color:%s'>O</b>"
                "  Col: %%{x}"
                "  Price: %%{y:.6g}"
                "<extra></extra>" % COLOR_BEAR
            ),
        ))

    # ── Pattern markers (16 signals, grouped into 8 UI toggles) ───────────────
    p_x   = result.get("pattern_markers_x", [])
    p_y   = result.get("pattern_markers_y", [])
    p_lab = result.get("pattern_labels",    [])
    p_col = result.get("pattern_colors",    [])

    # Partition by visual class: green up-triangle = bullish marker,
    # red down-triangle = bearish marker.  Filter by active pattern group.
    bull_mx: list = []; bull_my: list = []; bull_mt: list = []
    bear_mx: list = []; bear_my: list = []; bear_mt: list = []

    for _x, _y, _lab, _c in zip(p_x, p_y, p_lab, p_col):
        if _PATTERN_GROUP_MAP.get(_lab) not in active_groups:
            continue
        if _c == COLOR_BULL:
            bull_mx.append(_x); bull_my.append(_y); bull_mt.append(_lab)
        else:
            bear_mx.append(_x); bear_my.append(_y); bear_mt.append(_lab)

    if bull_mx:
        fig.add_trace(go.Scattergl(
            x=bull_mx,
            y=bull_my,
            mode="markers",
            marker=dict(
                symbol="triangle-up",
                size=14,
                color=COLOR_BULL,
                line=dict(color="#ffffff", width=1),
            ),
            name="Bullish Signal",
            text=bull_mt,
            hovertemplate=(
                "<b style='color:%s'>%%{text}</b>"
                "<br>Col: %%{x}"
                "<br>Price: %%{y:.6g}"
                "<extra></extra>" % COLOR_BULL
            ),
        ))

    if bear_mx:
        fig.add_trace(go.Scattergl(
            x=bear_mx,
            y=bear_my,
            mode="markers",
            marker=dict(
                symbol="triangle-down",
                size=14,
                color=COLOR_BEAR,
                line=dict(color="#ffffff", width=1),
            ),
            name="Bearish Signal",
            text=bear_mt,
            hovertemplate=(
                "<b style='color:%s'>%%{text}</b>"
                "<br>Col: %%{x}"
                "<br>Price: %%{y:.6g}"
                "<extra></extra>" % COLOR_BEAR
            ),
        ))

    # ── Trendline shapes (45° / 135°) ─────────────────────────────────────────
    # Drawn as layout shapes, gated by the user's group selection.
    show_resistance = PATTERN_GROUPS[6] in active_groups
    show_support    = PATTERN_GROUPS[7] in active_groups

    for tl in result.get("trendlines", []):
        sub = tl.get("subtype", "")
        if sub in ("bull_resistance", "bear_resistance") and not show_resistance:
            continue
        if sub in ("bull_support", "bear_support") and not show_support:
            continue
        line_color = COLOR_BULL if tl.get("type") == "bull" else COLOR_BEAR
        fig.add_shape(
            type="line",
            x0=tl["x0"], y0=tl["y0"], x1=tl["x1"], y1=tl["y1"],
            line=dict(color=line_color, width=2, dash="dot"),
            opacity=0.55,
            layer="below",
        )

    # ── Derived sizing values ─────────────────────────────────────────────────
    all_y   = bull_y + bear_y
    all_x   = bull_x + bear_x
    n_cols  = max(all_x) if all_x else 0

    # Initial X viewport: scales inversely with reversal so a 1-box chart (which
    # generates ~3× more columns than a 3-box chart) opens with equivalent context.
    # Formula: 50 * ceil(3 / reversal) → rev=1→150, rev=2→100, rev=3+→50.
    _rev      = max(1, result.get("reversal", 3))
    _viewport = 50 * math.ceil(3.0 / _rev)
    x_range   = [max(0, n_cols - _viewport), n_cols + 1] if n_cols > 0 else None

    # Y-axis dtick — one gridline per box so each X/O sits inside a square cell.
    y_dtick = box_size if box_size > 0 else None

    # ── Layout ────────────────────────────────────────────────────────────────
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(color=_FG_TEXT, size=14, family="Arial"),
            x=0.01,
        ),
        plot_bgcolor=_BG_APP,
        paper_bgcolor=_BG_APP,
        font=dict(color=_FG_TEXT, family="Arial"),
        dragmode="drawline",
        height=750,
        margin=dict(l=20, r=75, t=52, b=30),
        legend=dict(
            bgcolor=_BG_GRID,
            bordercolor=_BG_GRID,
            borderwidth=1,
            font=dict(color=_FG_TEXT, size=11),
            orientation="h",
            x=0.0,
            y=-0.05,
        ),
        # Drawn-line style: gold, 2 px, slightly transparent
        newshape=dict(
            line=dict(color="#f0a500", width=2, dash="solid"),
            opacity=0.9,
        ),
        # X-axis: column indices; vertical lines at every column boundary
        # (tick0=0.5, dtick=1) so each marker sits inside a square cell.
        # Combined with scaleanchor/scaleratio on Y, the cells are always square.
        xaxis=dict(
            showgrid=True,
            gridcolor=_BG_GRID,
            gridwidth=1,
            dtick=1,
            tick0=0.5,
            zeroline=False,
            showline=False,
            showticklabels=True,
            tickfont=dict(color=_FG_DIM, size=10),
            title=dict(text="Column", font=dict(color=_FG_DIM, size=11)),
            range=x_range,
        ),
        # Y-axis: price on the right; scaleanchor locks 1 column = 1 box visually
        # so a 45-degree drawn line equals exactly ±1 box_size per column.
        # tick0=0 aligns tick labels with actual box levels (0, bs, 2bs, ...) so
        # the axis labels match the X/O marker prices exactly.
        yaxis=dict(
            side="right",
            showgrid=True,
            gridcolor=_BG_GRID,
            gridwidth=1,
            zeroline=False,
            dtick=y_dtick,
            tick0=0,
            tickfont=dict(color=_FG_TEXT, size=11),
            title=dict(text="Price", font=dict(color=_FG_DIM, size=11)),
            tickformat=".6g",      # auto precision — removes trailing zeros
            scaleanchor="x",
            scaleratio=1.0 / box_size if box_size > 0 else 1.0,
        ),
    )

    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  LAYER 3 — STREAMLIT UI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Streamlit entry point.

    Session-state caching strategy
    --------------------------------
    Raw OHLCV data is keyed by (symbol, interval, limit).  Changing only the
    box parameters reuses the cached DataFrame and simply re-runs the engine —
    no extra network round-trip.  Clicking "Refresh" or changing any data
    parameter forces a fresh fetch.
    """
    st.set_page_config(
        page_title="P&F Chart — Quant Bot v3.6",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Dark CSS — mirrors the bot's #0d0d1a body background ─────────────────
    st.markdown(
        """
        <style>
        .stApp, .main .block-container       { background-color: #0d0d1a; }
        section[data-testid="stSidebar"]     { background-color: #0d0d1a;
                                               border-right: 1px solid #1e1e3a; }
        label, .stRadio label                { color: #e0e0e0 !important; }
        div[data-testid="stMetricValue"]     { color: #e0e0e0; font-weight: 700; }
        div[data-testid="stMetricLabel"]     { color: #6c757d; font-size: 0.78rem; }
        hr                                   { border-color: #1e1e3a; }
        .stButton > button                   { background-color: #1e1e3a;
                                               color: #e0e0e0;
                                               border: 1px solid #1e1e3a; }
        .stButton > button:hover             { background-color: #28a745;
                                               color: #ffffff; border-color: #28a745; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown(
        "<h2 style='color:#e0e0e0;margin-bottom:2px'>Point &amp; Figure Chart</h2>"
        "<p style='color:#6c757d;font-size:0.82rem;margin-top:0'>"
        "No-Code Quant Bot v3.6 — P&amp;F Module</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            "<p style='color:#e0e0e0;font-size:1rem;font-weight:600;"
            "margin-bottom:10px'>Chart Settings</p>",
            unsafe_allow_html=True,
        )

        # --- Data selection ---
        selected_symbol = (
            st.text_input(
                "Asset Symbol",
                value="BTCUSDT",
                help="Bybit perpetual symbol, e.g. BTCUSDT · ETHUSDT · SOLUSDT",
            )
            .strip()
            .upper()
        )

        selected_interval = st.selectbox(
            "Timeframe",
            options=["1", "5", "15", "30", "60", "240", "D"],
            index=4,                        # default: 60-minute
            format_func=lambda x: {
                "1": "1m", "5": "5m", "15": "15m", "30": "30m",
                "60": "1h", "240": "4h", "D": "1D",
            }[x],
            help="Candle interval passed to MarketDataBridge.get_prices()",
        )

        candle_limit = st.number_input(
            "Candles to fetch",
            min_value=100,
            max_value=5000,
            value=500,
            step=100,
            help="More candles = more P&F columns; larger fetches take longer",
        )

        st.markdown("---")

        # --- Box size engine ---
        st.markdown(
            "<p style='color:#e0e0e0;font-size:0.92rem;font-weight:600;"
            "margin-bottom:6px'>Box Size Engine</p>",
            unsafe_allow_html=True,
        )

        box_method = st.radio(
            "Method",
            options=["atr", "percentage", "traditional"],
            index=0,
            format_func=lambda m: {
                "atr":         "ATR  (dynamic)",
                "percentage":  "% of LTP  (dynamic)",
                "traditional": "Fixed value",
            }[m],
        )

        if box_method == "atr":
            box_value = float(
                st.number_input(
                    "ATR period",
                    min_value=2,
                    max_value=200,
                    value=14,
                    step=1,
                    help="Number of candles used to compute ATR (Wilder's RMA)",
                )
            )
        elif box_method == "percentage":
            box_value = float(
                st.number_input(
                    "Percentage  (%)",
                    min_value=0.01,
                    max_value=50.0,
                    value=0.5,
                    step=0.05,
                    format="%.2f",
                    help="0.5 → box = 0.5 % of the last close price",
                )
            )
        else:  # traditional
            box_value = float(
                st.number_input(
                    "Fixed box size",
                    min_value=0.0001,
                    value=100.0,
                    step=10.0,
                    format="%.4f",
                    help="Fixed price delta per box (e.g. 100 for BTC, 0.5 for small alts)",
                )
            )

        reversal = int(
            st.number_input(
                "Reversal  (boxes)",
                min_value=1,
                max_value=20,
                value=3,
                step=1,
                help="Boxes in the opposite direction required to open a new column",
            )
        )

        price_source = st.radio(
            "Price source",
            options=["High/Low", "Close"],
            index=0,
            horizontal=True,
            help=(
                "High/Low (standard): each candle tests High for extension "
                "and Low for reversal.  "
                "Close-only: uses only the closing price — fewer columns, "
                "smoother signal."
            ),
        )

        st.markdown("---")
        fetch_clicked = st.button("↻  Refresh / Fetch Data", use_container_width=True)

    # ── Session-state data cache ──────────────────────────────────────────────
    # Key encodes the three data-selection parameters only.  Box/reversal
    # changes skip the fetch and go straight to the engine.
    cache_key = f"pnf_data__{selected_symbol}__{selected_interval}__{int(candle_limit)}"

    if fetch_clicked or (cache_key not in st.session_state):
        with st.spinner(
            f"Fetching {int(candle_limit):,} candles — "
            f"{selected_symbol} [{selected_interval}] …"
        ):
            df_raw = MarketDataBridge().get_prices(
                symbol=selected_symbol,
                interval=selected_interval,
                limit=int(candle_limit),
            )

        if df_raw is None or df_raw.empty:
            st.error(
                f"No data returned for **{selected_symbol}** "
                f"[interval = {selected_interval}].  "
                "Verify the symbol name and Bybit API connectivity."
            )
            st.stop()

        st.session_state[cache_key] = df_raw

    df_raw: pd.DataFrame = st.session_state[cache_key]

    # ── Run P&F engine ────────────────────────────────────────────────────────
    engine = PnFEngine(
        box_method=box_method,
        box_value=box_value,
        reversal=reversal,
        price_source=price_source,
    )

    # Cache the engine result so that changing only the pattern selection
    # skips the expensive P&F column calculation entirely.
    _engine_key = (
        f"pnf_result__{cache_key}__{box_method}__"
        f"{box_value}__{reversal}__{price_source}"
    )
    if fetch_clicked or _engine_key not in st.session_state:
        with st.spinner("Building P&F columns …"):
            result = engine.build(df_raw)
        st.session_state[_engine_key] = result
    result: dict = st.session_state[_engine_key]

    box_size = result["box_size"]

    # ── Metrics bar ───────────────────────────────────────────────────────────
    n_cols   = len(result["columns"])
    n_bull   = sum(1 for c in result["columns"] if c["type"] == "X")
    n_bear   = n_cols - n_bull
    last_col = result["columns"][-1] if result["columns"] else None

    if last_col:
        if last_col["type"] == "X":
            last_dir = f"▲  BULL (X)"
        else:
            last_dir = f"▼  BEAR (O)"
    else:
        last_dir = "—"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Box Size",    f"{box_size:.4g}")
    c2.metric("Candles",     f"{len(df_raw):,}")
    c3.metric("P&F Columns", n_cols)
    c4.metric("X Columns",   n_bull)
    c5.metric("O Columns",   n_bear)
    c6.metric("Direction",   last_dir)

    # ── Chart ─────────────────────────────────────────────────────────────────
    # Initialise here so the sidebar tally below always has the variable in scope.
    selected_pattern_groups: list = []

    if not result["bull_x"] and not result["bear_x"]:
        st.warning(
            "Not enough price movement to form any P&F columns.  "
            "Try a **smaller box size** or fetch **more candles**."
        )
    else:
        chart_title = (
            f"{selected_symbol}  ·  {selected_interval}  ·  P&F  "
            f"[{box_method.upper()}  rev:{reversal}  box:{box_size:.4g}]"
        )

        # ── Pattern dropdown next to the viewport ──────────────────────────
        # 6:1 split — chart takes ~86 % of the row width; pattern selector
        # sits in the narrow right column as a compact multi-tick dropdown.
        _chart_col, _pat_col = st.columns([6, 1])

        with _pat_col:
            st.markdown(
                "<p style='color:#e0e0e0;font-size:0.82rem;font-weight:600;"
                "margin-bottom:2px'>Patterns</p>",
                unsafe_allow_html=True,
            )
            selected_pattern_groups = st.multiselect(
                "_pnf_patterns",
                options=PATTERN_GROUPS,
                default=[],
                label_visibility="collapsed",
                format_func=lambda x: (
                    x.split("(")[0].strip().rstrip(" /")
                ),
                help=(
                    "Tick one or more pattern families to overlay entry signals "
                    "on the chart.  All patterns are off by default.\n\n"
                    "Bullish signals = green ▲  |  Bearish signals = red ▼"
                ),
                key="pnf_pattern_groups",
            )

        with _chart_col:
            fig = build_pnf_figure(
                result,
                title=chart_title,
                selected_pattern_groups=selected_pattern_groups,
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "scrollZoom":     True,
                    "displayModeBar": True,
                    "modeBarButtonsToAdd":    ["drawline", "eraseshape"],
                    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                    "toImageButtonOptions": {
                        "format":   "png",
                        "filename": f"pnf_{selected_symbol}_{selected_interval}",
                        "width":    1600,
                        "height":   900,
                    },
                },
            )

    # ── Sidebar: pattern occurrence tally (B) ────────────────────────────────
    # Rendered AFTER engine.build() so result is available; appears below the
    # Fetch button in the sidebar (Streamlit preserves insertion order).
    with st.sidebar:
        if selected_pattern_groups and result["columns"]:
            st.markdown("---")
            st.markdown(
                "<p style='color:#e0e0e0;font-size:0.92rem;font-weight:600;"
                "margin-bottom:6px'>Pattern Occurrences</p>",
                unsafe_allow_html=True,
            )
            with st.expander("Signal tally (active groups)", expanded=False):
                p_labels = result.get("pattern_labels", [])
                p_colors = result.get("pattern_colors", [])
                active_set = set(selected_pattern_groups)

                # Count per group, split by direction
                bull_cnt: Counter = Counter()
                bear_cnt: Counter = Counter()
                for lab, col in zip(p_labels, p_colors):
                    grp = _PATTERN_GROUP_MAP.get(lab)
                    if grp and grp in active_set:
                        if col == COLOR_BULL:
                            bull_cnt[grp] += 1
                        else:
                            bear_cnt[grp] += 1

                total_bull = sum(bull_cnt.values())
                total_bear = sum(bear_cnt.values())

                tc1, tc2 = st.columns(2)
                tc1.metric("Bullish", total_bull)
                tc2.metric("Bearish", total_bear)

                if total_bull + total_bear == 0:
                    st.caption("No signals fired for the active groups.")
                else:
                    rows = []
                    for grp in selected_pattern_groups:
                        b = bull_cnt.get(grp, 0)
                        r = bear_cnt.get(grp, 0)
                        if b + r == 0:
                            continue
                        # Shorten label to fit sidebar width
                        short = grp.split("(")[0].strip()
                        bull_tag = (
                            f"<span style='color:#28a745'>▲{b}</span>" if b else ""
                        )
                        bear_tag = (
                            f"<span style='color:#dc3545'>▼{r}</span>" if r else ""
                        )
                        rows.append(
                            f"<small>{short}</small>: {bull_tag} {bear_tag}"
                        )
                    st.markdown("<br>".join(rows), unsafe_allow_html=True)

        # ── Sidebar: Export to Engine bridge (A) ─────────────────────────────
        if result["columns"]:
            st.markdown("---")
            st.markdown(
                "<p style='color:#e0e0e0;font-size:0.92rem;font-weight:600;"
                "margin-bottom:6px'>Live Engine Bridge</p>",
                unsafe_allow_html=True,
            )
            _exp_dir = "BULL" if result["columns"][-1]["type"] == "X" else "BEAR"
            _dir_col = "#28a745" if _exp_dir == "BULL" else "#dc3545"
            st.markdown(
                f"<small style='color:{_dir_col}'>Current direction: "
                f"<b>{_exp_dir}</b></small>",
                unsafe_allow_html=True,
            )
            if st.button(
                "⬆  Export P&F → engine.py filter",
                use_container_width=True,
                help=(
                    "Writes pnf_signal.json so engine.py uses this P&F direction "
                    "as a trade filter.  The engine treats the file as stale after 1 hour."
                ),
            ):
                try:
                    _last_price = float(df_raw["Close"].iloc[-1]) if df_raw is not None else 0.0
                    _payload = {
                        "symbol":     selected_symbol,
                        "direction":  _exp_dir,
                        "timestamp":  datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                        "valid":      True,
                        "box_size":   float(box_size),
                        "active_col": result.get("active_col_num", -1),
                        "last_price": _last_price,
                    }
                    _PNF_JSON_TMP.write_text(
                        json.dumps(_payload, indent=2), encoding="utf-8"
                    )
                    os.replace(str(_PNF_JSON_TMP), str(_PNF_JSON_PATH))
                    st.success(
                        f"Engine filter updated ✓  "
                        f"**{selected_symbol}** → **{_exp_dir}**  "
                        f"(expires in 1 h)"
                    )
                except Exception as _e:
                    _PNF_JSON_TMP.unlink(missing_ok=True)
                    st.error(f"Export failed: {_e}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
