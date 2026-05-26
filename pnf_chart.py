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

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from constants import COLOR_BEAR, COLOR_BULL
from data_bridge import BybitBridge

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

    # ── Price quantisation ────────────────────────────────────────────────────

    @staticmethod
    def _snap(price: float, box_size: float) -> float:
        """
        Floor-quantise `price` to the nearest box boundary.

        round(..., 10) is applied before floor() to correct floating-point
        representation errors that would cause an exact multiple like
        163.000000000001 to floor incorrectly down to 162.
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
            least 2 rows (as returned by BybitBridge.get_prices).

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
        snap      = lambda p: PnFEngine._snap(p, box_size)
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
        if use_close:
            h0 = l0 = snap(closes[0])
        else:
            h0 = snap(highs[0])
            l0 = snap(lows[0])

        if h0 > l0:
            # First candle has a tradeable range — X column starts one box above
            # the snapped low (the first level price has genuinely "risen into").
            open_x(l0 + box_size, h0)
        else:
            # Flat or Close-mode opening candle — seed a single-box X column.
            open_x(h0, h0)

        # ── Main processing loop (math unchanged) ─────────────────────────────
        for i in range(1, len(highs)):
            _cur[0] = i
            if use_close:
                hs = ls = snap(closes[i])
            else:
                hs = snap(highs[i])
                ls = snap(lows[i])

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

        return {
            "box_size":          box_size,
            "reversal":          self.reversal,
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

        def emit_bull(idx: int, price: float, label: str) -> None:
            markers_x.append(cn(idx)); markers_y.append(price)
            labels.append(label);      colors.append(COLOR_BULL)

        def emit_bear(idx: int, price: float, label: str) -> None:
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
        "columns":           [],
        "bull_x":            [],
        "bull_y":            [],
        "bear_x":            [],
        "bear_y":            [],
        "col_last_idx":      [],
        "timestamps":        [],
        "pattern_markers_x": [],
        "pattern_markers_y": [],
        "pattern_labels":    [],
        "pattern_colors":    [],
        "trendlines":        [],
    }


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
    show_boxes : draw vertical column gridlines if True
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

    # ── X markers (bullish columns) — WebGL to avoid SVG DOM overload ─────────
    if bull_x:
        fig.add_trace(go.Scattergl(
            x=bull_x,
            y=bull_y,
            mode="text",
            text=["X"] * len(bull_x),
            textfont=dict(
                family="Arial-Bold",
                size=24,
                color=COLOR_BULL,          # #28a745
            ),
            name="X  (Bull)",
            hovertemplate=(
                "<b style='color:%s'>X</b>"
                "  Col: %%{x}"
                "  Price: %%{y:.6g}"
                "<extra></extra>" % COLOR_BULL
            ),
        ))

    # ── O markers (bearish columns) — WebGL to avoid SVG DOM overload ─────────
    if bear_x:
        fig.add_trace(go.Scattergl(
            x=bear_x,
            y=bear_y,
            mode="text",
            text=["O"] * len(bear_x),
            textfont=dict(
                family="Arial-Bold",
                size=24,
                color=COLOR_BEAR,          # #dc3545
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

    # Y-axis dtick — cap at ~50 gridlines to prevent browser freeze.
    # A multiplier is applied when the total box count exceeds 50.
    if all_y and box_size > 0:
        total_boxes = round((max(all_y) - min(all_y)) / box_size) + 1
        if total_boxes > 50:
            multiplier  = math.ceil(total_boxes / 50)
            y_dtick     = multiplier * box_size
            y_dtick_box = multiplier * box_size
        else:
            y_dtick = y_dtick_box = box_size
    else:
        y_dtick = y_dtick_box = (box_size if box_size > 0 else None)

    # X-axis dtick — cap at ~100 vertical lines across the full dataset.
    # dtick=1 is only safe when the column count is small.
    if show_boxes and n_cols > 0:
        x_dtick = max(1, math.ceil(n_cols / 100))
    else:
        x_dtick = None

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
        # X-axis: column indices; vertical grid enabled only in box mode.
        # tick0=0.5 shifts gridlines to cell boundaries (between columns).
        # range initialises zoomed to the last 50 columns.
        xaxis=dict(
            showgrid=show_boxes,
            gridcolor=_BG_GRID,
            gridwidth=1,
            dtick=x_dtick,
            tick0=0.5 if show_boxes else None,
            zeroline=False,
            showline=False,
            showticklabels=True,
            tickfont=dict(color=_FG_DIM, size=10),
            title=dict(text="Column", font=dict(color=_FG_DIM, size=11)),
            range=x_range,
        ),
        # Y-axis: price on the right; scaleanchor locks 1 column = 1 box visually
        # so a 45-degree drawn line equals exactly ±1 box_size per column.
        # tick0 shifts gridlines by 0.5*box_size so they form cells around markers.
        yaxis=dict(
            side="right",
            showgrid=True,
            gridcolor=_BG_GRID,
            gridwidth=1,
            zeroline=False,
            dtick=y_dtick_box if show_boxes else y_dtick,
            tick0=0.5 * box_size if box_size > 0 else None,
            tickfont=dict(color=_FG_TEXT, size=11),
            title=dict(text="Price", font=dict(color=_FG_DIM, size=11)),
            tickformat=".6g",      # auto precision — removes trailing zeros
            scaleanchor="x",
            scaleratio=1.0 / box_size if box_size > 0 else 1.0,
            constrain="domain",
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
            help="Candle interval passed to BybitBridge.get_prices()",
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

        st.markdown("---")

        show_boxes = st.checkbox(
            "Show box grid",
            value=False,
            help="Draw vertical column lines so each X/O sits inside a visible cell",
        )

        st.markdown("---")
        st.markdown(
            "<p style='color:#e0e0e0;font-size:0.92rem;font-weight:600;"
            "margin-bottom:6px'>Pattern Recognition</p>",
            unsafe_allow_html=True,
        )

        selected_pattern_groups = st.multiselect(
            "Active pattern families",
            options=PATTERN_GROUPS,
            default=PATTERN_GROUPS,
            help=(
                "Each group bundles the matching bullish + bearish variants "
                "of one of the 16 canonical P&F signals.  Bullish triggers "
                "render as green up-triangles, bearish as red down-triangles."
            ),
        )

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
            df_raw = BybitBridge().get_prices(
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
    )

    with st.spinner("Building P&F columns …"):
        result = engine.build(df_raw)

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
        fig = build_pnf_figure(
            result,
            title=chart_title,
            show_boxes=show_boxes,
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


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
