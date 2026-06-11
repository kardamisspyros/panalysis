import logging
from typing import Optional
import customtkinter as ctk
import tkinter.ttk as ttk
import json
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from r_analytics_bridge import PortfolioRiskMetrics
from quant_overlay import QuantConfig

logger = logging.getLogger("QuantBot.UI")

from app_paths import PROJECT_ROOT, STRATEGIES_DIR
_STRAT_DIR = STRATEGIES_DIR

_SYS_PREFIXES = ("ml_", "tpsl_", "signal_history", "scanner_", "pnf_")

def _list_strategies() -> list:
    return sorted(
        f.stem for f in _STRAT_DIR.glob("*.json")
        if not any(f.stem.startswith(p) for p in _SYS_PREFIXES)
    )

_IND_VALUES = ["RSI", "RSI_Bounce", "SMA_Direction", "EMA_Direction", "EMA", "SMA2_Align", "SMA3_Align", "EMA2_Align", "EMA_SMA_Align", "RSR_Rolling", "Trinity_RRS", "MACD", "MACD_Hist", "CCI",
               "PSAR_Trend", "ADX", "ADX_Surge", "ADX_Drop",
               "DI_plus", "DI_minus", "DI_Diff", "DI_Diff_MA",
               "Aroon_Up", "Aroon_Down", "Aroon_Diff",
               "RSI_SMA", "StochRSI"]
_TF_VALUES  = ["1", "5", "15", "30", "60", "240", "D", "W", "M"]

# Default parameter strings shown in the Params entry for each indicator.
_IND_DEFAULT_PARAMS: dict[str, str] = {
    "RSI":          "14",
    "RSI_Bounce":   "14,70,30",
    "SMA_Direction":"20",
    "EMA_Direction":"20",
    "EMA":          "20",
    "SMA2_Align":   "20,50",
    "SMA3_Align":   "20,50,200",
    "EMA2_Align":   "20,50",
    "EMA_SMA_Align":"20,50",
    "RSR_Rolling":  "20",
    "Trinity_RRS":  "14,1.0",
    "MACD":         "12,26,9",
    "MACD_Hist":    "12,26,9",
    "CCI":          "20",
    "PSAR_Trend":   "0.02,0.2",
    "PSAR":         "0.02,0.2",
    "ADX":          "14",
    "ADX_Surge":    "14,10,5,16",
    "ADX_Drop":     "14,10,5,40",
    "DI_plus":      "14",
    "DI_minus":     "14",
    "DI_Diff":      "14",
    "DI_Diff_MA":   "14,10",
    "Aroon_Up":     "25",
    "Aroon_Down":   "25",
    "Aroon_Diff":   "25",
    "RSI_SMA":      "14,21",
    "StochRSI":     "14,3,80,20",
}

# ── Palette ────────────────────────────────────────────────────────────────────
_BG0  = "#f0f0f0"   # window root
_BG1  = "#ffffff"   # sidebar / header
_BG2  = "#f7f7f7"   # cards / scroll areas
_BG3  = "#e5e5e5"   # elevated elements / inputs
_T1   = "#111111"   # primary text
_T2   = "#444444"   # secondary text
_T3   = "#888888"   # muted / placeholder
_GRN  = "#28a745"   # profit / bull / active
_GRN2 = "#2e7d32"   # profit hover
_RED  = "#dc3545"   # loss / bear / inactive
_RED2 = "#c62828"   # loss hover


def _om(**kw):
    """Default light CTkOptionMenu style kwargs."""
    return dict(fg_color=_BG3, button_color=_BG3, button_hover_color="#d5d5d5",
                text_color=_T1, dropdown_fg_color=_BG1,
                dropdown_hover_color=_BG3, dropdown_text_color=_T1, **kw)


def _en(**kw):
    """Default light CTkEntry style kwargs."""
    return dict(fg_color=_BG1, border_color=_BG3, text_color=_T1,
                placeholder_text_color=_T3, **kw)


def _btn(**kw):
    """Default neutral CTkButton style kwargs."""
    return dict(fg_color=_BG3, hover_color="#d5d5d5", text_color=_T1,
                corner_radius=5, **kw)


def _card_hdr(parent, text):
    """Bold section header + separator inside a card frame."""
    ctk.CTkLabel(parent, text=text, font=("Arial", 12, "bold"),
                 text_color=_T1).pack(anchor="w", padx=12, pady=(10, 4))
    ctk.CTkFrame(parent, height=1, fg_color=_BG3).pack(fill="x", padx=12, pady=(0, 6))


import re as _re

# ──────────────────────────────────────────────────────────────────────────────

class _OptResultsProxy:
    """
    Masquerades as a CTkLabel for engine.py (.configure(text=..., text_color=...)).
    Parses the optimizer output string and populates a ttk.Treeview table.
    """
    _PAT = _re.compile(
        r'(\w+):\s+TP=([\d.]+)%\s+SL=([\d.]+)%\s+\S+\s+'
        r'Trades=(\d+)\s+WinRate=([\d.]+)%\s+PF=([^\s]+)\s+'
        r'Net=([+\-][\d.]+)%\s+MaxDD=([\d.]+)%\s+EV=([+\-][\d.]+)%/trade'
    )

    def __init__(self, tree, err_lbl):
        self._tree = tree
        self._err  = err_lbl

    def configure(self, **kw):
        text  = kw.get("text", "")
        color = kw.get("text_color", _T1)
        for iid in self._tree.get_children():
            self._tree.delete(iid)

        if not text or text.startswith("—") or text.startswith("❌"):
            self._err.configure(text=text, text_color=color)
            self._err.pack(anchor="w", padx=12, pady=6)
            return

        self._err.pack_forget()
        self._err.configure(text="")

        for line in text.strip().splitlines():
            m = self._PAT.search(line.strip())
            if not m:
                continue
            d, tp, sl, tr, wr, pf, net, dd, ev = m.groups()
            try:
                tag = "pos" if float(net) >= 0 else "neg"
            except ValueError:
                tag = "even"
            self._tree.insert("", "end",
                values=(d, f"{tp}%", f"{sl}%", tr, f"{wr}%",
                        pf, f"{net}%", f"{dd}%", f"{ev}%"),
                tags=(tag,))


# ──────────────────────────────────────────────────────────────────────────────

import math as _math
import time as _time

from matplotlib.ticker import Locator as _Locator


class _BoxGridLocator(_Locator):
    """
    Y-axis locator for the desktop P&F canvas.

    Places gridlines at (n + 0.5) * box_size so each X/O marker at n * box_size
    sits centred inside its cell.  Matches Plotly's tick0 = 0.5 * box_size
    behaviour.  Self-adaptive: never returns more than ~40 visible ticks,
    replacing the separate _pnf_on_ylim_changed swap logic.
    """
    _STEPS = (1, 2, 5, 10, 25, 50, 100, 250, 500)

    def __init__(self, box_size: float) -> None:
        super().__init__()
        self._bs = box_size

    def __call__(self) -> list:
        bs = self._bs
        if bs <= 0 or self.axis is None:
            return []
        vmin, vmax = self.axis.get_view_interval()
        n_vis = (vmax - vmin) / bs
        mult = self._STEPS[-1]
        for m in self._STEPS:
            if n_vis / m <= 40:
                mult = m
                break
        step = bs * mult
        half = bs * 0.5
        n_lo = _math.floor((vmin - half) / step) - 1
        n_hi = _math.ceil((vmax - half) / step) + 1
        return [n * step + half for n in range(n_lo, n_hi + 1)]


class _BoxCenterLocator(_Locator):
    """
    Y-axis tick locator for box-price labels.

    Places major ticks at exact box prices: n × box_size (multiples of box_size
    anchored at price 0).  These coincide with X/O marker positions so the label
    '95000' appears exactly where the 95000 marker sits — not shifted to a cell
    boundary like _BoxGridLocator.

    _BoxGridLocator continues to serve as the minor-tick locator, drawing the
    cell-boundary gridlines between markers without emitting labels.
    """
    _STEPS = (1, 2, 5, 10, 25, 50, 100, 250, 500)

    def __init__(self, box_size: float) -> None:
        super().__init__()
        self._bs = box_size

    def __call__(self) -> list:
        bs = self._bs
        if bs <= 0 or self.axis is None:
            return []
        vmin, vmax = self.axis.get_view_interval()
        n_vis = (vmax - vmin) / bs
        mult  = self._STEPS[-1]
        for m in self._STEPS:
            if n_vis / m <= 40:
                mult = m
                break
        step = bs * mult
        n_lo = _math.floor(vmin / step) - 1
        n_hi = _math.ceil(vmax  / step) + 1
        return [n * step for n in range(n_lo, n_hi + 1)]


class _PnFController:
    """
    Custom mouse event controller for the P&F matplotlib canvas.

    States
    ------
    idle      — default; cursor feedback only
    pan       — left-drag inside axes: translate both limits
    scale_x   — left-drag on bottom X-axis zone: geometric horizontal scaling
    scale_y   — left-drag on right Y-axis zone: geometric vertical scaling
    trendline — draw-mode active: click+drag draws a persistent dashed line on ax1
    hcount    — Shift+drag in draw mode: horizontal count L-shape with target marker
    """

    _AX_MARGIN  = 52   # pixel tolerance for axis-zone hit testing
    _SPLIT_TOL  = 7    # pixel tolerance for split-divider hit testing

    def __init__(self, canvas, get_ax1, get_ax2=None, on_split_change=None,
                 on_tool_reset=None):
        self.canvas          = canvas
        self.get_ax1         = get_ax1          # callable → always returns current ax1
        self.get_ax2         = get_ax2          # callable → always returns current ax2 (or None)
        self.on_split_change = on_split_change  # callback(ratio: float, final: bool)
        self.on_tool_reset   = on_tool_reset    # callback() — double-right-click resets tool
        self._draw_mode       = "off"  # "off" | "free" | "snap" | "hcount"
        self._box_size        = 1.0
        self._state           = "idle"
        self._trendlines      = []    # [(x0,y0,x1,y1,mode) …] in data coordinates
        self._line_artists    = []    # Line2D artists, parallel to _trendlines
        self._line_labels     = []    # Text artists (angle °), parallel to _trendlines
        self._selected_idx    = None  # int index of selected trendline, or None
        self._pending         = None  # (x0,y0) start of the line being drawn
        # ── Blit-based live preview ───────────────────────────────────────────
        # Background captured once on press; each motion restores it and draws
        # only the animated preview artist — zero full chart rerenders per drag.
        self._bg_snap    = None   # renderer snapshot; None = stale
        self._prev_tl    = None   # animated Line2D — trendline drag preview
        self._prev_angle = None   # animated Text — live degree readout while drawing
        self._prev_hclh  = None   # animated Line2D — hcount horizontal segment
        self._prev_hclv  = None   # animated Line2D — hcount vertical segment
        self._prev_hcsc  = None   # animated PathCollection — hcount target marker
        self._h_counts        = []    # [(x0,y0,x1,target_y) …] horizontal count data
        self._h_count_artists = []    # [line_h, line_v, scat] per saved count
        self._press_x    = self._press_y = 0
        self._xlim0      = self._ylim0 = None
        self._last_pan_t = 0.0   # perf_counter timestamp of last pan/scale redraw
        self._blit_mgr   = None  # PnFBlitManager — LOD culling during pan/scroll
        self._scroll_restore_id = None   # pending after() ID for scroll LOD restore
        self._cids       = []
        self._bind()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _bind(self):
        c = self.canvas
        self._cids = [
            c.mpl_connect("scroll_event",         self._on_scroll),
            c.mpl_connect("button_press_event",   self._on_press),
            c.mpl_connect("button_release_event", self._on_release),
            c.mpl_connect("motion_notify_event",  self._on_motion),
            c.mpl_connect("key_press_event",      self._on_key),
        ]
        # Canvas must have keyboard focus to receive key events
        c.get_tk_widget().bind("<Button-1>", lambda _e: c.get_tk_widget().focus_set(), add="+")

    def unbind_all(self):
        for cid in self._cids:
            self.canvas.mpl_disconnect(cid)
        self._cids = []

    # ── Public interface ──────────────────────────────────────────────────────

    def set_draw_mode(self, mode: str):
        """mode: 'off' | 'free' | 'snap' | 'hcount'"""
        self._draw_mode = mode
        self._pending   = None
        self._remove_preview()
        if mode != "off":
            self._deselect()

    def set_box_size(self, box_size: float):
        self._box_size = max(box_size, 1e-10)

    def set_blit_manager(self, mgr: "object") -> None:
        """Register a PnFBlitManager for LOD culling and background recapture."""
        self._blit_mgr = mgr

    def _snap_coords(self, x: float, y: float) -> "tuple[float, float]":
        """Snap (x, y) to the nearest box-center: integer column, nearest box level."""
        return round(x), round(y / self._box_size) * self._box_size

    def _make_angle_label(self, ax1, x0, y0, x1, y1, color):
        """Create a persistent angle (°) Text label anchored at the line's
        right-hand endpoint. Returns the Text artist."""
        deg = self._line_angle_deg(x0, y0, x1, y1)
        ax_, ay_ = (x1, y1) if x1 >= x0 else (x0, y0)
        return ax1.text(
            ax_, ay_, f"{deg:+.1f}°", color=color, fontsize=8, fontweight="bold",
            ha="left", va="bottom", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color,
                      lw=0.5, alpha=0.8))

    def redraw_trendlines(self, ax1):
        """Re-paint all saved trendlines and horizontal counts onto a freshly-cleared ax1."""
        self._selected_idx = None   # selection is lost after fig.clf()
        self._line_artists = []
        self._line_labels  = []
        for entry in self._trendlines:
            x0, y0, x1, y1 = entry[:4]
            mode = entry[4] if len(entry) > 4 else "free"
            color = "#f0a500" if mode == "snap" else "#1976d2"
            ls    = "-"       if mode == "snap" else "--"
            line, = ax1.plot([x0, x1], [y0, y1],
                             color=color, linewidth=1.5, linestyle=ls,
                             zorder=5, picker=5)
            self._line_artists.append(line)
            self._line_labels.append(
                self._make_angle_label(ax1, x0, y0, x1, y1, color))
        self._h_count_artists = []
        for hc in self._h_counts:
            arts = self._draw_h_count(ax1, *hc)
            self._h_count_artists.append(arts)

    def clear_trendlines(self):
        self._trendlines.clear()
        self._line_artists.clear()
        self._line_labels.clear()
        self._selected_idx = None
        self._h_counts.clear()
        self._h_count_artists.clear()

    # ── Zone detection ────────────────────────────────────────────────────────

    def _axis_zone(self, event) -> str:
        """Return 'x', 'y', or '' based on mouse position vs. ax1 bounding box."""
        ax1 = self.get_ax1()
        if ax1 is None:
            return ""
        bbox = ax1.get_window_extent()
        m = self._AX_MARGIN
        ex, ey = event.x, event.y
        if bbox.x0 <= ex <= bbox.x1 and bbox.y0 - m <= ey < bbox.y0:
            return "x"
        if bbox.x1 < ex <= bbox.x1 + m and bbox.y0 <= ey <= bbox.y1:
            return "y"
        return ""

    def _is_split_zone(self, event) -> bool:
        """Return True when mouse hovers over the divider between ax1 and ax2."""
        if self.get_ax2 is None or self.on_split_change is None:
            return False
        ax2 = self.get_ax2()
        if ax2 is None:
            return False
        ax1 = self.get_ax1()
        if ax1 is None:
            return False
        b1  = ax1.get_window_extent()
        b2  = ax2.get_window_extent()
        mid = (b1.y0 + b2.y1) / 2
        return abs(event.y - mid) < self._SPLIT_TOL and b1.x0 <= event.x <= b1.x1

    def _update_cursor(self, event):
        zone   = self._axis_zone(event)
        widget = self.canvas.get_tk_widget()
        try:
            if self._is_split_zone(event):
                widget.config(cursor="sb_v_double_arrow")
            elif zone == "x":
                widget.config(cursor="sb_h_double_arrow")
            elif zone == "y":
                widget.config(cursor="sb_v_double_arrow")
            elif event.inaxes is not None:
                widget.config(cursor="crosshair" if self._draw_mode != "off" else "fleur")
            else:
                widget.config(cursor="")
        except Exception:
            pass

    # ── Event handlers ────────────────────────────────────────────────────────

    def _on_scroll(self, event):
        if self._state != "idle":   # never zoom while drawing or panning
            return
        ax1 = self.get_ax1()
        if ax1 is None or event.inaxes is None:
            return
        factor = 0.85 if event.button == "up" else (1.0 / 0.85)
        xc, yc = event.xdata, event.ydata
        xl, xr = ax1.get_xlim()
        yb, yt = ax1.get_ylim()
        ax1.set_xlim([xc + (xl - xc) * factor, xc + (xr - xc) * factor])
        ax1.set_ylim([yc + (yb - yc) * factor, yc + (yt - yc) * factor])
        self._bg_snap = None        # viewport changed; stale any cached snapshot
        # LOD: hide grid for this scroll tick, restore after 200 ms of inactivity
        if self._blit_mgr is not None:
            self._blit_mgr.hide_annotations()
            if self._scroll_restore_id is not None:
                try:
                    self.canvas.get_tk_widget().after_cancel(self._scroll_restore_id)
                except Exception:
                    pass
            def _scroll_restore():
                self._scroll_restore_id = None
                if self._blit_mgr is not None:
                    self._blit_mgr.show_annotations()
                    self.canvas.draw_idle()
                    try:
                        self.canvas.get_tk_widget().after(
                            120, self._blit_mgr.capture_background)
                    except Exception:
                        pass
            self._scroll_restore_id = self.canvas.get_tk_widget().after(
                200, _scroll_restore)
        self.canvas.draw_idle()

    def _on_press(self, event):
        ax1 = self.get_ax1()
        if ax1 is None:
            return

        # Right-click: double → reset tool; single → delete trendline or h-count under cursor
        if event.button == 3:
            if getattr(event, "dblclick", False):
                if self.on_tool_reset is not None:
                    self.on_tool_reset()
                return
            hit = self._trendline_hit(event)
            if hit is not None:
                self._delete_trendline(hit)
                return
            hit = self._hcount_hit(event)
            if hit is not None:
                self._delete_hcount(hit)
            return

        if event.button != 1:
            return

        zone = self._axis_zone(event)

        if self._draw_mode != "off" and event.inaxes == ax1 and event.xdata is not None:
            x, y = event.xdata, event.ydata
            shift_held = event.key is not None and "shift" in str(event.key).lower()
            use_hcount = self._draw_mode == "hcount" or shift_held
            if use_hcount:
                x, y = self._snap_coords(x, y)
                self._state   = "hcount"
                self._pending = (x, y)
                self._capture_bg()
                # Animated artists — excluded from normal renders, only drawn via blit
                self._prev_hclh, = ax1.plot(
                    [x, x], [y, y], color="#7c3aed", linewidth=1.2,
                    linestyle="--", alpha=0.55, zorder=5, animated=True)
                self._prev_hclv, = ax1.plot(
                    [x, x], [y, y], color="#7c3aed", linewidth=1.2,
                    linestyle="--", alpha=0.55, zorder=5, animated=True)
                self._prev_hcsc = ax1.scatter(
                    [], [], marker="s", c="black", s=50,
                    alpha=0.55, zorder=6, animated=True)
            else:
                if self._draw_mode == "snap":
                    x, y = self._snap_coords(x, y)
                self._state   = "trendline"
                self._pending = (x, y)
                color = "#f0a500" if self._draw_mode == "snap" else "#1976d2"
                self._capture_bg()
                self._prev_tl, = ax1.plot(
                    [x, x], [y, y], color=color, linewidth=1.2,
                    linestyle=":", alpha=0.75, zorder=5, animated=True)
                self._prev_angle = ax1.text(
                    x, y, "", color=color, fontsize=9, fontweight="bold",
                    ha="left", va="bottom", zorder=6, animated=True,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec=color, lw=0.6, alpha=0.85))
            return

        if self._is_split_zone(event):
            self._state   = "split"
            self._press_y = event.y
            return

        if zone == "x":
            self._state   = "scale_x"
            self._press_x = event.x
            self._xlim0   = list(ax1.get_xlim())
            return

        if zone == "y":
            self._state   = "scale_y"
            self._press_y = event.y
            self._ylim0   = list(ax1.get_ylim())
            return

        if event.inaxes == ax1:
            # Left-click on an existing trendline → select it (no pan)
            hit = self._trendline_hit(event)
            if hit is not None:
                self._select_trendline(hit)
                return
            # Click on empty canvas → deselect and pan
            self._deselect()
            self._state   = "pan"
            self._press_x = event.x
            self._press_y = event.y
            self._xlim0   = list(ax1.get_xlim())
            self._ylim0   = list(ax1.get_ylim())
            # LOD: suppress expensive Y-grid during continuous pan frames
            if self._blit_mgr is not None:
                self._blit_mgr.hide_annotations()

    def _on_release(self, event):
        ax1 = self.get_ax1()
        needs_redraw = False

        if self._state == "trendline" and self._pending and ax1:
            x0, y0 = self._pending
            x1 = event.xdata if (event.inaxes == ax1 and event.xdata is not None) else x0
            y1 = event.ydata if (event.inaxes == ax1 and event.ydata is not None) else y0
            if self._draw_mode == "snap":
                x1, y1 = self._snap_coords(x1, y1)
            self._remove_preview()          # remove animated artists; screen update via draw_idle below
            if abs(x1 - x0) > 0.05:
                mode  = self._draw_mode
                color = "#f0a500" if mode == "snap" else "#1976d2"
                ls    = "-"       if mode == "snap" else "--"
                line, = ax1.plot([x0, x1], [y0, y1],
                                 color=color, linewidth=1.5, linestyle=ls,
                                 zorder=5, picker=5)
                self._trendlines.append((x0, y0, x1, y1, mode))
                self._line_artists.append(line)
                self._line_labels.append(
                    self._make_angle_label(ax1, x0, y0, x1, y1, color))
            needs_redraw = True             # always redraw to erase blit preview

        elif self._state == "hcount" and self._pending and ax1:
            x0, y0 = self._pending
            x1_raw = event.xdata if (event.inaxes == ax1 and event.xdata is not None) else x0
            y_cur  = event.ydata if (event.inaxes == ax1 and event.ydata is not None) else y0
            x1, _  = self._snap_coords(x1_raw, y0)
            width  = abs(x1 - x0)
            self._remove_preview()
            if width > 0:
                direction = 1 if y_cur >= y0 else -1
                target_y  = y0 + direction * width * self._box_size
                arts = self._draw_h_count(ax1, x0, y0, x1, target_y)
                self._h_counts.append((x0, y0, x1, target_y))
                self._h_count_artists.append(arts)
            needs_redraw = True

        elif self._state == "split" and self.on_split_change is not None:
            ratio = self._split_ratio_from_y(event.y)
            if ratio is not None:
                self.on_split_change(ratio, True)

        if needs_redraw:
            self._bg_snap = None            # snapshot is now stale
            self.canvas.draw_idle()         # single full redraw to commit the result

        # LOD restore + background recapture after pan ends
        if self._blit_mgr is not None and self._state == "pan":
            self._blit_mgr.show_annotations()
            # Recapture background 120 ms after release so the final draw_idle
            # completes and the canvas geometry is stable before we snapshot.
            try:
                self.canvas.get_tk_widget().after(
                    120, self._blit_mgr.capture_background)
            except Exception:
                pass

        self._state   = "idle"
        self._pending = None

    _PAN_INTERVAL = 1.0 / 60   # 60 FPS cap for pan / scale redraws

    def _on_motion(self, event):
        ax1 = self.get_ax1()
        if ax1 is None:
            return

        if self._state == "idle":
            self._update_cursor(event)
            return

        # ── Pan / scale: full redraw capped at 60 FPS ─────────────────────────
        if self._state in ("pan", "scale_x", "scale_y"):
            now = _time.perf_counter()
            if now - self._last_pan_t < self._PAN_INTERVAL:
                return
            self._last_pan_t = now

            if self._state == "pan" and self._xlim0 is not None:
                bbox = ax1.get_window_extent()
                if bbox.width < 1 or bbox.height < 1:
                    return
                xs  = (self._xlim0[1] - self._xlim0[0]) / bbox.width
                ys  = (self._ylim0[1] - self._ylim0[0]) / bbox.height
                dpx = event.x - self._press_x
                dpy = event.y - self._press_y
                ax1.set_xlim([self._xlim0[0] - dpx * xs, self._xlim0[1] - dpx * xs])
                ax1.set_ylim([self._ylim0[0] - dpy * ys, self._ylim0[1] - dpy * ys])

            elif self._state == "scale_x" and self._xlim0 is not None:
                dpx    = event.x - self._press_x
                factor = _math.exp(-dpx * 0.006)
                center = (self._xlim0[0] + self._xlim0[1]) / 2
                half   = (self._xlim0[1] - self._xlim0[0]) * factor / 2
                ax1.set_xlim([center - half, center + half])

            elif self._state == "scale_y" and self._ylim0 is not None:
                dpy    = event.y - self._press_y
                factor = _math.exp(dpy * 0.006)
                center = (self._ylim0[0] + self._ylim0[1]) / 2
                half   = (self._ylim0[1] - self._ylim0[0]) * factor / 2
                ax1.set_ylim([center - half, center + half])

            self.canvas.draw_idle()
            return

        if self._state == "split" and self.on_split_change is not None:
            ratio = self._split_ratio_from_y(event.y)
            if ratio is not None:
                self.on_split_change(ratio, False)
            return

        # ── Trendline preview via blit — NO full rerender per frame ───────────
        if self._state == "trendline" and self._pending and event.inaxes == ax1:
            if event.xdata is None or event.ydata is None:
                return
            x0, y0 = self._pending
            x1, y1 = event.xdata, event.ydata
            if self._draw_mode == "snap":
                x1, y1 = self._snap_coords(x1, y1)
            if self._prev_tl is not None and self._bg_snap is not None:
                self._prev_tl.set_xdata([x0, x1])
                self._prev_tl.set_ydata([y0, y1])
                if self._prev_angle is not None:
                    self._prev_angle.set_position((x1, y1))
                    self._prev_angle.set_text(
                        f"{self._line_angle_deg(x0, y0, x1, y1):+.1f}°")
                self._blit_preview(ax1, self._prev_tl, self._prev_angle)
            return

        # ── Horizontal count preview via blit ─────────────────────────────────
        if self._state == "hcount" and self._pending and event.inaxes == ax1:
            if event.xdata is None or event.ydata is None:
                return
            x0, y0 = self._pending
            x1, _  = self._snap_coords(event.xdata, y0)
            width  = abs(x1 - x0)
            if width > 0 and self._bg_snap is not None:
                direction = 1 if event.ydata >= y0 else -1
                target_y  = y0 + direction * width * self._box_size
                if self._prev_hclh is not None:
                    self._prev_hclh.set_xdata([x0, x1])
                    self._prev_hclh.set_ydata([y0, y0])
                if self._prev_hclv is not None:
                    self._prev_hclv.set_xdata([x1, x1])
                    self._prev_hclv.set_ydata([y0, target_y])
                if self._prev_hcsc is not None:
                    import numpy as _np
                    self._prev_hcsc.set_offsets(_np.array([[x1, target_y]]))
                self._blit_preview(ax1,
                                   self._prev_hclh, self._prev_hclv,
                                   self._prev_hcsc)

    # ── Trendline selection / deletion ───────────────────────────────────────

    def _trendline_hit(self, event) -> "int | None":
        """Return the index of the first trendline whose Line2D contains event."""
        for i, line in enumerate(self._line_artists):
            try:
                hit, _ = line.contains(event)
                if hit:
                    return i
            except Exception:
                pass
        return None

    def _select_trendline(self, idx: int) -> None:
        self._deselect()
        self._selected_idx = idx
        try:
            self._line_artists[idx].set_linewidth(2.5)
            self._line_artists[idx].set_color("#ff6b35")
        except IndexError:
            self._selected_idx = None
            return
        self.canvas.draw_idle()

    def _deselect(self) -> None:
        if self._selected_idx is None:
            return
        try:
            self._line_artists[self._selected_idx].set_linewidth(1.5)
            self._line_artists[self._selected_idx].set_color("#1976d2")
        except IndexError:
            pass
        self._selected_idx = None

    def _delete_trendline(self, idx: int) -> None:
        try:
            self._line_artists[idx].remove()
        except Exception:
            pass
        try:
            self._line_labels[idx].remove()
        except Exception:
            pass
        self._line_artists.pop(idx)
        if idx < len(self._line_labels):
            self._line_labels.pop(idx)
        self._trendlines.pop(idx)
        if self._selected_idx == idx:
            self._selected_idx = None
        elif self._selected_idx is not None and self._selected_idx > idx:
            self._selected_idx -= 1
        self.canvas.draw_idle()

    def _on_key(self, event) -> None:
        if event.key in ("delete", "backspace") and self._selected_idx is not None:
            self._delete_trendline(self._selected_idx)

    def _split_ratio_from_y(self, y_px) -> "float | None":
        """Convert a canvas y pixel to an ax1 height-fraction (0.20–0.80)."""
        fb   = self.canvas.figure.get_window_extent()
        T, B = 0.94, 0.04
        span = fb.height * (T - B)
        if span <= 0:
            return None
        ratio = 1.0 - (y_px - fb.y0 - B * fb.height) / span
        return max(0.20, min(0.80, ratio))

    # ── Horizontal Count helpers ──────────────────────────────────────────────

    def _draw_h_count(self, ax1, x0, y0, x1, ty):
        """Commit an L-shape for one horizontal count. Returns [line_h, line_v, scatter]."""
        _COL = "#7c3aed"
        lh, = ax1.plot([x0, x1], [y0, y0], color=_COL, linewidth=1.5,
                       linestyle="-", zorder=5)
        lv, = ax1.plot([x1, x1], [y0, ty],  color=_COL, linewidth=1.5,
                       linestyle="-", zorder=5)
        sc   = ax1.scatter([x1], [ty], marker="s", c="black", s=50, zorder=6)
        return [lh, lv, sc]

    def _hcount_hit(self, event) -> "int | None":
        for i, arts in enumerate(self._h_count_artists):
            for art in arts[:2]:   # check horizontal and vertical lines only
                try:
                    hit, _ = art.contains(event)
                    if hit:
                        return i
                except Exception:
                    pass
        return None

    def _delete_hcount(self, idx: int) -> None:
        for art in self._h_count_artists[idx]:
            try:
                art.remove()
            except Exception:
                pass
        self._h_count_artists.pop(idx)
        self._h_counts.pop(idx)
        self.canvas.draw_idle()

    # ── Blit helpers ──────────────────────────────────────────────────────────

    def _capture_bg(self):
        """Synchronously render the canvas and save a pixel snapshot.
        Must be called once at drag-start, before any animated artist is drawn.
        Animated artists (animated=True) are excluded from the render, so the
        snapshot is guaranteed to be preview-free."""
        try:
            self.canvas.draw()
            self._bg_snap = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        except Exception:
            self._bg_snap = None

    def _blit_preview(self, ax1, *artists):
        """Restore the snapshot and overdraw just the given animated artists.
        One blit call per frame — no full chart rerender."""
        if self._bg_snap is None:
            return
        try:
            self.canvas.restore_region(self._bg_snap)
            for art in artists:
                if art is not None:
                    ax1.draw_artist(art)
            self.canvas.blit(self.canvas.figure.bbox)
        except Exception:
            pass

    def _line_angle_deg(self, x0: float, y0: float, x1: float, y1: float) -> float:
        """Trendline inclination in degrees, in P&F square-cell space.

        Y is normalised to boxes and X to columns, so the value matches the
        on-screen angle when cells are square (45° = exactly one box per column).
        Sign is independent of drag direction: positive = rising to the right,
        negative = falling to the right.
        """
        dx = x1 - x0
        dy = (y1 - y0) / self._box_size if self._box_size else (y1 - y0)
        if dx < 0:
            dx, dy = -dx, -dy
        return _math.degrees(_math.atan2(dy, dx))

    def _remove_preview(self):
        """Remove all animated preview artists from the axes."""
        for attr in ("_prev_tl", "_prev_angle", "_prev_hclh", "_prev_hclv", "_prev_hcsc"):
            art = getattr(self, attr, None)
            if art is not None:
                try:
                    art.remove()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._bg_snap = None


# ──────────────────────────────────────────────────────────────────────────────

class UIBuilderMixin:

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _setup_debounced_resize(self, canvas):
        """Debounce matplotlib resize to prevent freeze during window drag.

        Queries the CURRENT widget size after the delay instead of using the
        stale event dimensions — avoids the figure rendering at the wrong size.
        """
        tk_widget = canvas.get_tk_widget()
        _after_id = [None]

        def _do_resize():
            try:
                w = tk_widget.winfo_width()
                h = tk_widget.winfo_height()
                if w > 10 and h > 10:
                    evt = type("_E", (), {"width": w, "height": h})()
                    canvas.resize(evt)
                    canvas.draw_idle()
            except Exception:
                pass

        def _debounced(event):
            if _after_id[0] is not None:
                self.after_cancel(_after_id[0])
            _after_id[0] = self.after(300, _do_resize)

        tk_widget.unbind("<Configure>")
        tk_widget.bind("<Configure>", _debounced)

    def _fix_scroll_region(self, scrollable_frame):
        """Bind <Configure> on the internal canvas so its scrollregion stays
        in sync with the content size during window resize."""
        try:
            canvas = scrollable_frame._parent_canvas
        except AttributeError:
            return

        def _on_canvas_resize(event):
            try:
                canvas.configure(scrollregion=canvas.bbox("all"))
            except Exception:
                pass

        canvas.bind("<Configure>", _on_canvas_resize, add="+")

    def _bind_scroll(self, scrollable_frame):
        """Forward <MouseWheel> from every descendant to the scrollable canvas."""
        self._fix_scroll_region(scrollable_frame)
        canvas = scrollable_frame._parent_canvas

        def _on_wheel(event):
            canvas.yview_scroll(-int(event.delta / 120), "units")

        def _recurse(widget):
            widget.bind("<MouseWheel>", _on_wheel, add="+")
            for child in widget.winfo_children():
                _recurse(child)

        _recurse(scrollable_frame)

    def _apply_treeview_style(self):
        """Configure light ttk.Treeview styles."""
        style = ttk.Style()
        style.theme_use("default")

        # Standard table (history, live trades, …)
        style.configure("Dark.Treeview",
            background=_BG1, foreground=_T1,
            rowheight=26, fieldbackground=_BG1,
            bordercolor=_BG3, borderwidth=0, font=("Arial", 10))
        style.configure("Dark.Treeview.Heading",
            background=_BG3, foreground=_T2, relief="flat",
            font=("Arial", 10, "bold"))
        style.map("Dark.Treeview",
            background=[("selected", "#cce5ff")],
            foreground=[("selected", _T1)])
        style.map("Dark.Treeview.Heading",
            background=[("active", "#d5d5d5")])

        # Larger table for optimization results
        style.configure("OptResult.Treeview",
            background=_BG1, foreground=_T1,
            rowheight=34, fieldbackground=_BG1,
            bordercolor=_BG3, borderwidth=0, font=("Arial", 12))
        style.configure("OptResult.Treeview.Heading",
            background=_BG3, foreground=_T2, relief="flat",
            font=("Arial", 11, "bold"))
        style.map("OptResult.Treeview",
            background=[("selected", "#cce5ff")],
            foreground=[("selected", _T1)])
        style.map("OptResult.Treeview.Heading",
            background=[("active", "#d5d5d5")])

    def _sort_tree(self, tree, col, reverse):
        """Click-to-sort a Treeview column; toggles asc/desc on each click."""
        rows = [(tree.set(iid, col), iid) for iid in tree.get_children("")]
        try:
            rows.sort(reverse=reverse,
                      key=lambda x: float(
                          x[0].replace("%", "").replace("+", "").replace("—", "0")))
        except ValueError:
            rows.sort(reverse=reverse, key=lambda x: x[0].lower())
        for i, (_, iid) in enumerate(rows):
            tree.move(iid, "", i)
            existing = [t for t in tree.item(iid, "tags") if t not in ("even", "odd")]
            tree.item(iid, tags=existing + ["even" if i % 2 == 0 else "odd"])
        tree.heading(col, command=lambda: self._sort_tree(tree, col, not reverse))

    # ── Main build ────────────────────────────────────────────────────────────
    def build_ui(self):
        ctk.set_appearance_mode("light")
        self.configure(fg_color=_BG0)
        self._apply_treeview_style()

        # ── CONTEXT HEADER ────────────────────────────────────────────────────
        _hdr = ctk.CTkFrame(self, fg_color=_BG1, height=52, corner_radius=0)
        _hdr.pack(side="top", fill="x")
        _hdr.pack_propagate(False)

        _hdr_l = ctk.CTkFrame(_hdr, fg_color="transparent")
        _hdr_l.pack(side="left", padx=(10, 0), fill="y")

        def _lbl(p, t):
            ctk.CTkLabel(p, text=t, font=("Arial", 9),
                         text_color=_T3).pack(side="left", padx=(6, 2))

        _lbl(_hdr_l, "ASSETS")
        self.asset_entry = ctk.CTkEntry(
            _hdr_l, placeholder_text="BTCUSDT, ETHUSDT",
            width=190, **_en(), font=("Arial", 11))
        self.asset_entry.pack(side="left")
        self.asset_entry.insert(0, "BTCUSDT")

        _lbl(_hdr_l, "LIMIT")
        self.limit_entry = ctk.CTkEntry(
            _hdr_l, width=70, **_en(), font=("Arial", 11))
        self.limit_entry.pack(side="left")
        self.limit_entry.insert(0, "1000")

        _lbl(_hdr_l, "TF1")
        self.chart_tf1_menu = ctk.CTkOptionMenu(
            _hdr_l, values=_TF_VALUES, width=68,
            **_om(), font=("Arial", 11))
        self.chart_tf1_menu.pack(side="left")
        self.chart_tf1_menu.set("15")

        _lbl(_hdr_l, "TF2")
        self.chart_tf2_menu = ctk.CTkOptionMenu(
            _hdr_l, values=_TF_VALUES, width=68,
            **_om(), font=("Arial", 11))
        self.chart_tf2_menu.pack(side="left")
        self.chart_tf2_menu.set("30")

        _lbl(_hdr_l, "ATR(14)")
        self.atr_tf_menu = ctk.CTkOptionMenu(
            _hdr_l, values=_TF_VALUES, width=58, **_om())
        self.atr_tf_menu.set("60")
        self.atr_tf_menu.pack(side="left", padx=(2, 2))
        self.atr_display = ctk.CTkLabel(
            _hdr_l, text="—", width=90, anchor="w",
            font=("Arial", 11, "bold"), text_color="#f0b429")
        self.atr_display.pack(side="left", padx=(2, 8))

        # Right: date input + live switch
        _hdr_r = ctk.CTkFrame(_hdr, fg_color="transparent")
        _hdr_r.pack(side="right", padx=(0, 12), fill="y")

        self.live_switch = ctk.CTkSwitch(
            _hdr_r, text="LIVE", command=self.toggle_live,
            button_color=_GRN, button_hover_color=_GRN2,
            progress_color=_GRN2, text_color=_T1,
            font=("Arial", 11, "bold"))
        self.live_switch.pack(side="right", padx=(10, 0))

        self._date_ctx = ctk.CTkFrame(_hdr_r, fg_color="transparent")
        self._date_ctx.pack(side="right", fill="y")

        ctk.CTkLabel(self._date_ctx, text="DATE",
                     font=("Arial", 9), text_color=_T3
                     ).pack(side="left", padx=(8, 3))

        ctk.CTkButton(self._date_ctx, text="◀◀", width=32, height=28,
                      **_btn(), font=("Arial", 10),
                      command=lambda: self._nav_date(-30)
                      ).pack(side="left", padx=(0, 1))
        ctk.CTkButton(self._date_ctx, text="◀", width=26, height=28,
                      **_btn(), font=("Arial", 10),
                      command=lambda: self._nav_date(-1)
                      ).pack(side="left", padx=(0, 2))

        self._date_var = ctk.StringVar(value=datetime.now().strftime("%Y-%m-%d 00:00"))
        self.datetime_entry = ctk.CTkEntry(
            self._date_ctx, placeholder_text="YYYY-MM-DD HH:MM",
            textvariable=self._date_var,
            width=144, **_en(), font=("Arial", 11))
        self.datetime_entry.pack(side="left")

        ctk.CTkButton(self._date_ctx, text="▶", width=26, height=28,
                      **_btn(), font=("Arial", 10),
                      command=lambda: self._nav_date(1)
                      ).pack(side="left", padx=(2, 1))
        ctk.CTkButton(self._date_ctx, text="▶▶", width=32, height=28,
                      **_btn(), font=("Arial", 10),
                      command=lambda: self._nav_date(30)
                      ).pack(side="left", padx=(0, 6))

        _PRESETS = ["Quick…", "Today", "-1 Day", "-1 Week",
                    "-1 Month", "-3 Months", "-6 Months", "-1 Year"]
        self._date_preset_menu = ctk.CTkOptionMenu(
            self._date_ctx, values=_PRESETS, width=104,
            **_om(), font=("Arial", 10),
            command=self._set_quick_date)
        self._date_preset_menu.pack(side="left")

        self._live_lbl = ctk.CTkLabel(
            _hdr_r, text="● LIVE ACTIVE",
            font=("Arial", 11, "bold"), text_color=_GRN)
        # packed by toggle_live() when enabled

        # ── BODY: nav sidebar + content ────────────────────────────────────────
        _body = ctk.CTkFrame(self, fg_color=_BG0, corner_radius=0)
        _body.pack(fill="both", expand=True)

        # NAV sidebar
        self.sidebar = ctk.CTkFrame(_body, fg_color=_BG1, width=108,
                                    corner_radius=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkFrame(self.sidebar, height=1, fg_color=_BG3).pack(fill="x")
        ctk.CTkLabel(self.sidebar, text="Q·B",
                     font=("Arial", 11, "bold"),
                     text_color=_T3).pack(pady=(10, 14))

        # Direct nav buttons — always visible
        _DIRECT = [
            ("📊", "Dashboard", "📊 Live Dashboard"),
            ("📝", "Builder",   "📝 Strategy Builder"),
            ("📈", "P&F Chart", "📈 P&F Chart"),
        ]
        self._nav_btns: dict = {}
        for icon, label, tab_key in _DIRECT:
            b = ctk.CTkButton(
                self.sidebar, text=f"{icon}\n{label}",
                width=92, height=56, corner_radius=6,
                fg_color="transparent", hover_color=_BG3,
                text_color=_T2, font=("Arial", 9),
                command=lambda k=tab_key: self._nav_to(k))
            b.pack(pady=2, padx=8)
            self._nav_btns[tab_key] = b

        # Separator + dropdown for secondary tabs
        ctk.CTkFrame(self.sidebar, height=1, fg_color=_BG3).pack(
            fill="x", padx=8, pady=(10, 4))
        ctk.CTkLabel(self.sidebar, text="MORE", font=("Arial", 7),
                     text_color=_T3).pack()

        _MORE = ["🔬 Strategy BT", "📋 Signal History",
                 "📒 Live Trades", "🔍 Scanner", "📊 Market Breadth"]
        self._more_var = ctk.StringVar(value="More  ▾")
        self._more_menu = ctk.CTkOptionMenu(
            self.sidebar,
            values=_MORE,
            variable=self._more_var,
            width=92, height=32, corner_radius=6,
            **_om(),
            font=("Arial", 9),
            command=self._nav_to_more,
        )
        self._more_menu.pack(padx=8, pady=(2, 6))

        # Main content frame
        self.main_frame = ctk.CTkFrame(_body, fg_color=_BG0, corner_radius=0)
        self.main_frame.pack(side="right", fill="both", expand=True)

        self.tabview = ctk.CTkTabview(
            self.main_frame,
            fg_color=_BG1,
            segmented_button_fg_color=_BG1,
            segmented_button_selected_color=_BG3,
            segmented_button_selected_hover_color="#d5d5d5",
            segmented_button_unselected_color=_BG1,
            segmented_button_unselected_hover_color=_BG2,
            text_color=_T2,
            command=self._on_tab_change)
        self.tabview.pack(fill="both", expand=True)

        self.tab_chart        = self.tabview.add("📊 Live Dashboard")
        self.tab_rules        = self.tabview.add("📝 Strategy Builder")
        self.tab_strategy_bt  = self.tabview.add("🔬 Strategy BT")
        self.tab_history      = self.tabview.add("📋 Signal History")
        self.tab_live_trades  = self.tabview.add("📒 Live Trades")
        self.tab_scanner      = self.tabview.add("🔍 Scanner")
        self.tab_pnf          = self.tabview.add("📈 P&F Chart")
        self.tab_risk_metrics = self.tabview.add("📉 Risk Metrics")

        self._build_dashboard_tab()
        self._build_strategy_builder_tab()
        self._build_strategy_bt_tab()
        self._build_history_tab()
        self._build_live_trades_tab()
        self._build_scanner_tab()
        self._build_pnf_tab()
        self._build_risk_metrics_tab()

        # Matplotlib canvases (packed into tab_tf1 / tab_tf2)
        # Charts remain dark-themed for readability regardless of the app's light theme
        _CH_BG  = "#1e1e1e"   # figure outer background
        _AX_BG  = "#2b2b2b"   # axes inner background

        self.fig1, (self.ax_mtf1, self.ax_stf1) = plt.subplots(
            2, 1, figsize=(10, 8), sharex=True,
            gridspec_kw={"height_ratios": [1, 1]})
        self.fig1.patch.set_facecolor(_CH_BG)
        self.fig1.subplots_adjust(hspace=0.12, bottom=0.14)
        for _ax in (self.ax_mtf1, self.ax_stf1):
            _ax.set_facecolor(_AX_BG)
            _ax.tick_params(colors="white", labelsize=8)
            _ax.spines[:].set_color("#555555")
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=self.tab_tf1)
        self.canvas1.get_tk_widget().pack(fill="both", expand=True)
        self._setup_debounced_resize(self.canvas1)

        self.fig2, (self.ax_mtf2, self.ax_stf2) = plt.subplots(
            2, 1, figsize=(10, 8), sharex=True,
            gridspec_kw={"height_ratios": [1, 1]})
        self.fig2.patch.set_facecolor(_CH_BG)
        self.fig2.subplots_adjust(hspace=0.12, bottom=0.14)
        for _ax in (self.ax_mtf2, self.ax_stf2):
            _ax.set_facecolor(_AX_BG)
            _ax.tick_params(colors="white", labelsize=8)
            _ax.spines[:].set_color("#555555")
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=self.tab_tf2)
        self.canvas2.get_tk_widget().pack(fill="both", expand=True)
        self._setup_debounced_resize(self.canvas2)

        # Keep layout (incl. all CTkScrollableFrames) visually correct during
        # window drag-resize.  update_idletasks() flushes pending geometry
        # calculations so widgets don't appear "gone" mid-drag.
        self._resize_after_id = None
        def _on_window_resize(event):
            if event.widget is not self:
                return
            if self._resize_after_id is not None:
                try:
                    self.after_cancel(self._resize_after_id)
                except Exception:
                    pass
            self._resize_after_id = self.after(16, self.update_idletasks)
        self.bind("<Configure>", _on_window_resize)
        # Redraw charts when window is restored from minimized state.
        # Filter to only the top-level window (not child widgets).
        self.bind("<Map>", lambda e: self._redraw_live_charts() if e.widget is self else None)

        if not self.notifier.enabled:
            self.update_status(
                "⚠️  Telegram DISABLED — TELEGRAM_BOT_TOKEN or "
                "TELEGRAM_CHAT_ID missing from .env\n\n"
                "Signals will still be calculated and shown here.")
            logger.warning("Telegram credentials not configured.")

        # Hide the built-in tab-button row AFTER all add() calls are complete.
        # Must be last: each tabview.add() internally re-grids the segmented button.
        self.tabview._segmented_button.grid_remove()
        self.tabview._segmented_button.master.grid_rowconfigure(0, minsize=0, pad=0)

        self._nav_to("📝 Strategy Builder")
        self.after(400, self._refresh_benchmark_bar)

    def _redraw_live_charts(self):
        """Schedule a non-blocking redraw of the Live Dashboard matplotlib canvases.
        Called on tab switch and window restore to prevent blank/corrupted charts."""
        for canvas in (getattr(self, "canvas1", None), getattr(self, "canvas2", None)):
            if canvas is None:
                continue
            try:
                canvas.draw_idle()
            except Exception:
                pass

    def _on_tab_change(self):
        """Redraw charts whenever the Live Dashboard or P&F tab becomes active."""
        try:
            active = self.tabview.get()
            if active == "📊 Live Dashboard":
                self.after(50, self._redraw_live_charts)
            elif active == "📈 P&F Chart":
                self.after(50, self._redraw_pnf_canvas)
        except Exception:
            pass

    def _refresh_chart_asset_menu(self):
        """Sync the dashboard asset selector with the current header asset list."""
        self._sync_asset_menu(self.chart_asset_menu, self.chart_asset_var)

    def _refresh_sbt_asset_menu(self):
        """Sync the Strategy BT asset selector with the current header asset list."""
        self._sync_asset_menu(self.sbt_asset_menu, self.sbt_asset_var)

    def _sync_asset_menu(self, menu, var):
        assets = self.get_asset_list()
        if not assets:
            return
        menu.configure(values=assets)
        if var.get() not in assets:
            var.set(assets[0])

    def _nav_to(self, tab_key):
        """Switch tab and update active nav button highlight."""
        self.tabview.set(tab_key)
        for k, b in self._nav_btns.items():
            if k == tab_key:
                b.configure(fg_color=_BG3, text_color=_T1)
            else:
                b.configure(fg_color="transparent", text_color=_T2)

    def _nav_to_more(self, tab_key):
        """Navigate to a secondary tab from the dropdown and reset dropdown label."""
        self._more_var.set("More  ▾")
        if tab_key == "📊 Market Breadth":
            from breadth_ui import open_breadth_window
            open_breadth_window(self)
        else:
            self._nav_to(tab_key)

    # ── Tab: Live Dashboard ────────────────────────────────────────────────────
    def _build_dashboard_tab(self):
        # Asset selector bar
        _dash_hdr = ctk.CTkFrame(self.tab_chart, fg_color=_BG3,
                                 corner_radius=0, height=36)
        _dash_hdr.pack(fill="x")
        _dash_hdr.pack_propagate(False)

        ctk.CTkLabel(_dash_hdr, text="Chart Asset:",
                     font=("Arial", 10), text_color=_T2
                     ).pack(side="left", padx=(10, 4))

        self.chart_asset_var = ctk.StringVar(value="—")
        self.chart_asset_menu = ctk.CTkOptionMenu(
            _dash_hdr, variable=self.chart_asset_var,
            values=["—"], width=170, **_om(), font=("Arial", 11))
        self.chart_asset_menu.pack(side="left")

        ctk.CTkButton(_dash_hdr, text="↻", width=30, height=26,
                      **_btn(), font=("Arial", 12),
                      command=self._refresh_chart_asset_menu
                      ).pack(side="left", padx=(4, 0))

        ctk.CTkLabel(_dash_hdr,
                     text="← refresh to pick a different asset from the header list",
                     font=("Arial", 9), text_color=_T3
                     ).pack(side="left", padx=(8, 0))

        self.dashboard_tabs = ctk.CTkTabview(
            self.tab_chart, fg_color=_BG2,
            segmented_button_fg_color=_BG2,
            segmented_button_selected_color=_BG3,
            segmented_button_selected_hover_color="#d5d5d5",
            segmented_button_unselected_color=_BG2,
            text_color=_T2)
        self.dashboard_tabs.pack(fill="both", expand=True)

        self.tab_tf1     = self.dashboard_tabs.add("📈 TF1")
        self.tab_tf2     = self.dashboard_tabs.add("📈 TF2")
        self.tab_signals = self.dashboard_tabs.add("📡 All Signals")

        sig_hdr = ctk.CTkFrame(self.tab_signals, fg_color=_BG3, corner_radius=0)
        sig_hdr.pack(fill="x", padx=5, pady=(8, 0))
        for col_text, col_w in [
            ("Asset", 110), ("TF", 55), ("Signal", 180),
            ("MTF %", 85), ("STF %", 85), ("ADX", 75),
            ("Gate", 75), ("Size×", 65), ("Win Prob%", 80),
        ]:
            ctk.CTkLabel(sig_hdr, text=col_text, width=col_w,
                         font=("Arial", 11, "bold"),
                         text_color=_T2).pack(side="left", padx=6, pady=6)

        self.signals_scroll = ctk.CTkScrollableFrame(
            self.tab_signals, fg_color=_BG2)
        self.signals_scroll.pack(fill="both", expand=True, padx=5, pady=5)
        self._fix_scroll_region(self.signals_scroll)
        self._signal_rows: dict = {}

    # ── Tab: Strategy Builder ──────────────────────────────────────────────────
    def _build_strategy_builder_tab(self):
        master = ctk.CTkFrame(self.tab_rules, fg_color="transparent")
        master.pack(fill="both", expand=True)

        # Left: rule sub-tabs
        self.rules_side = ctk.CTkFrame(master, fg_color="transparent")
        self.rules_side.pack(side="left", fill="both", expand=True, padx=(0, 4))

        self.builder_tabview = ctk.CTkTabview(
            self.rules_side, fg_color=_BG1,
            segmented_button_fg_color=_BG1,
            segmented_button_selected_color=_BG3,
            segmented_button_selected_hover_color="#d5d5d5",
            segmented_button_unselected_color=_BG1,
            text_color=_T2)
        self.builder_tabview.pack(fill="both", expand=True)

        self.tab_waterfall = self.builder_tabview.add("🌊 Waterfall")
        self.tab_gate      = self.builder_tabview.add("🚪 Gate Rules")
        self.tab_mtf_bhv   = self.builder_tabview.add("📈 MTF Behavior")

        # Waterfall sub-tab
        ctk.CTkLabel(self.tab_waterfall, text="Waterfall Builder",
                     font=("Arial", 15, "bold"), text_color=_T1).pack(pady=(8, 2))

        # ── RSR_Rolling benchmark info bar ────────────────────────────────────
        _bench_bar = ctk.CTkFrame(self.tab_waterfall, fg_color=_BG2, corner_radius=4)
        _bench_bar.pack(fill="x", padx=6, pady=(0, 4))
        ctk.CTkLabel(_bench_bar, text="ETF Benchmark:",
                     font=("Arial", 10), text_color=_T3
                     ).pack(side="left", padx=(8, 4), pady=5)
        self._bench_label = ctk.CTkLabel(
            _bench_bar, text="—", font=("Arial", 10, "bold"), text_color=_T2)
        self._bench_label.pack(side="left", pady=5)
        ctk.CTkButton(_bench_bar, text="Change", width=64, height=24,
                      **_btn(), font=("Arial", 10),
                      command=self._open_benchmark_change_dialog
                      ).pack(side="right", padx=(4, 8), pady=5)

        self.asset_entry.bind("<Return>",   lambda _e: self._refresh_benchmark_bar())
        self.asset_entry.bind("<FocusOut>", lambda _e: self._refresh_benchmark_bar())

        wf_hdr = ctk.CTkFrame(self.tab_waterfall, fg_color=_BG3, corner_radius=4)
        wf_hdr.pack(fill="x", padx=6, pady=(2, 0))
        for ht, hw in [("Active", 42), ("TF", 60), ("Indicator", 118),
                       ("Params", 78), ("Op", 60), ("Value", 68), ("Signal", 76)]:
            ctk.CTkLabel(wf_hdr, text=ht, width=hw,
                         font=("Arial", 10, "bold"),
                         text_color=_T2).pack(side="left", padx=3, pady=4)

        ctk.CTkButton(self.tab_waterfall, text="+ Add Layer",
                      **_btn(), width=140,
                      command=self.add_rule_ui).pack(pady=5)

        self.rules_container = ctk.CTkScrollableFrame(
            self.tab_waterfall, fg_color=_BG2)
        self.rules_container.pack(pady=3, fill="both", expand=True, padx=6)
        self._fix_scroll_region(self.rules_container)

        # Gate Rules sub-tab
        ctk.CTkLabel(self.tab_gate, text="Gate Rules",
                     font=("Arial", 15, "bold"), text_color=_T1).pack(pady=(8, 0))
        ctk.CTkLabel(self.tab_gate,
                     text="Prerequisites — direction controls which signal side is blocked on fail.",
                     font=("Arial", 10), text_color=_T3).pack(pady=(0, 4))

        gate_hdr = ctk.CTkFrame(self.tab_gate, fg_color=_BG3, corner_radius=4)
        gate_hdr.pack(fill="x", padx=6, pady=(2, 0))
        for ht, hw in [("Active", 42), ("Ind. TF", 60), ("Indicator", 118),
                       ("Params", 78), ("Op", 60), ("Value", 68), ("Signal", 76)]:
            ctk.CTkLabel(gate_hdr, text=ht, width=hw,
                         font=("Arial", 10, "bold"),
                         text_color=_T2).pack(side="left", padx=3, pady=4)

        ctk.CTkButton(self.tab_gate, text="+ Add Gate Rule",
                      **_btn(), width=150,
                      command=self.add_gate_rule_ui).pack(pady=5)

        self.gate_rules_container = ctk.CTkScrollableFrame(
            self.tab_gate, fg_color=_BG2)
        self.gate_rules_container.pack(pady=3, fill="both", expand=True, padx=6)
        self._fix_scroll_region(self.gate_rules_container)

        # MTF Behavior sub-tab
        ctk.CTkLabel(self.tab_mtf_bhv, text="MTF Behavior Rules",
                     font=("Arial", 15, "bold"), text_color=_T1).pack(pady=(8, 0))
        ctk.CTkLabel(self.tab_mtf_bhv,
                     text="Signal only if MTF crossed threshold ≥ N times in last M candles.",
                     font=("Arial", 10), text_color=_T3).pack(pady=(0, 4))

        bhv_hdr = ctk.CTkFrame(self.tab_mtf_bhv, fg_color=_BG3, corner_radius=4)
        bhv_hdr.pack(fill="x", padx=6, pady=(2, 0))
        for ht, hw in [("Active", 42), ("TF", 60), ("Direction", 90),
                       ("Threshold%", 88), ("Min ×", 60), ("Lookback", 75), ("Signal", 76)]:
            ctk.CTkLabel(bhv_hdr, text=ht, width=hw,
                         font=("Arial", 10, "bold"),
                         text_color=_T2).pack(side="left", padx=3, pady=4)

        ctk.CTkButton(self.tab_mtf_bhv, text="+ Add Rule",
                      **_btn(), width=130,
                      command=self.add_mtf_behavior_rule_ui).pack(pady=5)

        self.mtf_bhv_container = ctk.CTkScrollableFrame(
            self.tab_mtf_bhv, fg_color=_BG2)
        self.mtf_bhv_container.pack(pady=3, fill="both", expand=True, padx=6)
        self._fix_scroll_region(self.mtf_bhv_container)

        # Right: scrollable controls panel
        self.controls_side = ctk.CTkScrollableFrame(
            master, width=365, fg_color="transparent")
        self.controls_side.pack(side="right", fill="y", padx=(4, 2), pady=2)

        # ── Card: Strategy Management ──────────────────────────────────────────
        _sc = ctk.CTkFrame(self.controls_side, fg_color=_BG2, corner_radius=8)
        _sc.pack(fill="x", padx=6, pady=(6, 4))
        _card_hdr(_sc, "Strategy Management")

        self.strategy_var = ctk.StringVar(value="Select Strategy")
        self.strategy_selector = ctk.CTkOptionMenu(
            _sc, variable=self.strategy_var, values=["Scanning..."], **_om())
        self.strategy_selector.pack(fill="x", padx=12, pady=(0, 4))

        self.strat_name_entry = ctk.CTkEntry(
            _sc, placeholder_text="New Strategy Name", **_en())
        self.strat_name_entry.pack(fill="x", padx=12, pady=(0, 4))

        _sb = ctk.CTkFrame(_sc, fg_color="transparent")
        _sb.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkButton(_sb, text="💾 Save", width=110,
                      **_btn(), command=self.save_strategy).pack(side="left")
        ctk.CTkButton(_sb, text="📂 Load Selected",
                      fg_color=_GRN2, hover_color=_GRN,
                      text_color=_T1, corner_radius=5,
                      command=self.load_strategy).pack(side="right")

        # ── Card: Signal Logic ─────────────────────────────────────────────────
        _lc = ctk.CTkFrame(self.controls_side, fg_color=_BG2, corner_radius=8)
        _lc.pack(fill="x", padx=6, pady=4)
        _card_hdr(_lc, "Signal Logic")

        ctk.CTkLabel(_lc, text="MTF Pullback Threshold (%)",
                     font=("Arial", 11), text_color=_T2).pack(anchor="w", padx=12)
        _thr = ctk.CTkFrame(_lc, fg_color="transparent")
        _thr.pack(fill="x", padx=12, pady=(2, 6))
        ctk.CTkLabel(_thr, text="TF1:", font=("Arial", 10),
                     text_color=_T2, width=32).pack(side="left")
        self.threshold_tf1_entry = ctk.CTkEntry(_thr, width=70, **_en())
        self.threshold_tf1_entry.pack(side="left", padx=(2, 10))
        self.threshold_tf1_entry.insert(0, "40")
        ctk.CTkLabel(_thr, text="TF2:", font=("Arial", 10),
                     text_color=_T2, width=32).pack(side="left")
        self.threshold_tf2_entry = ctk.CTkEntry(_thr, width=70, **_en())
        self.threshold_tf2_entry.pack(side="left", padx=(2, 0))
        self.threshold_tf2_entry.insert(0, "40")

        ctk.CTkLabel(_lc, text="MTF Crossover Trigger (%)",
                     font=("Arial", 11), text_color=_T2).pack(anchor="w", padx=12)
        _trg = ctk.CTkFrame(_lc, fg_color="transparent")
        _trg.pack(fill="x", padx=12, pady=(2, 6))
        ctk.CTkLabel(_trg, text="TF1:", font=("Arial", 10),
                     text_color=_T2, width=32).pack(side="left")
        self.trigger_tf1_entry = ctk.CTkEntry(_trg, width=70, **_en())
        self.trigger_tf1_entry.pack(side="left", padx=(2, 10))
        self.trigger_tf1_entry.insert(0, "20")
        ctk.CTkLabel(_trg, text="TF2:", font=("Arial", 10),
                     text_color=_T2, width=32).pack(side="left")
        self.trigger_tf2_entry = ctk.CTkEntry(_trg, width=70, **_en())
        self.trigger_tf2_entry.pack(side="left", padx=(2, 0))
        self.trigger_tf2_entry.insert(0, "20")

        ctk.CTkLabel(_lc, text="STF Restriction Filter",
                     font=("Arial", 11), text_color=_T2).pack(anchor="w", padx=12, pady=(4, 0))
        
        # TF1 Filter
        _flt1 = ctk.CTkFrame(_lc, fg_color="transparent")
        _flt1.pack(fill="x", padx=12, pady=(2, 4))
        ctk.CTkLabel(_flt1, text="TF1:", font=("Arial", 10),
                     text_color=_T2, width=32).pack(side="left")
        self.stf_filter_tf1_op = ctk.CTkOptionMenu(
            _flt1, values=["None", ">", "<"], width=60, **_om())
        self.stf_filter_tf1_op.pack(side="left", padx=(0, 4))
        self.stf_filter_tf1_op.set(">")
        self.stf_filter_tf1_val = ctk.CTkEntry(
            _flt1, placeholder_text="% e.g. 75", **_en())
        self.stf_filter_tf1_val.pack(side="left", fill="x", expand=True)
        self.stf_filter_tf1_val.insert(0, "75")
        
        # TF2 Filter
        _flt2 = ctk.CTkFrame(_lc, fg_color="transparent")
        _flt2.pack(fill="x", padx=12, pady=(0, 6))
        ctk.CTkLabel(_flt2, text="TF2:", font=("Arial", 10),
                     text_color=_T2, width=32).pack(side="left")
        self.stf_filter_tf2_op = ctk.CTkOptionMenu(
            _flt2, values=["None", ">", "<"], width=60, **_om())
        self.stf_filter_tf2_op.pack(side="left", padx=(0, 4))
        self.stf_filter_tf2_op.set(">")
        self.stf_filter_tf2_val = ctk.CTkEntry(
            _flt2, placeholder_text="% e.g. 75", **_en())
        self.stf_filter_tf2_val.pack(side="left", fill="x", expand=True)
        self.stf_filter_tf2_val.insert(0, "75")

        # ── Card: GARCH Vol-Targeting ──────────────────────────────────────────
        _vtc = ctk.CTkFrame(self.controls_side, fg_color=_BG2, corner_radius=8)
        _card_hdr(_vtc, "GARCH Vol-Targeting (Sizing)")

        self.vol_targeting_var = ctk.IntVar(value=0)
        ctk.CTkCheckBox(
            _vtc, text="Enable GARCH vol-targeting",
            variable=self.vol_targeting_var,
            fg_color=_GRN, hover_color=_GRN2, checkmark_color=_T1,
            text_color=_T1, font=("Arial", 11),
        ).pack(anchor="w", padx=12, pady=(0, 6))

        _vt_row = ctk.CTkFrame(_vtc, fg_color="transparent")
        _vt_row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(_vt_row, text="Target σ%:", font=("Arial", 10),
                     text_color=_T2, width=72).pack(side="left")
        self.vol_target_vol_entry = ctk.CTkEntry(_vt_row, width=70, **_en())
        self.vol_target_vol_entry.insert(0, "1.0")
        self.vol_target_vol_entry.pack(side="left", padx=(2, 0))
        ctk.CTkLabel(_vt_row, text="(neutral ×1.0)",
                     font=("Arial", 9), text_color=_T3).pack(side="left", padx=(6, 0))

        _vs_row = ctk.CTkFrame(_vtc, fg_color="transparent")
        _vs_row.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkLabel(_vs_row, text="Current σ_t:", font=("Arial", 10),
                     text_color=_T2, width=72).pack(side="left")
        self.vol_sigma_lbl = ctk.CTkLabel(
            _vs_row, text="—", font=("Arial", 10, "bold"), text_color=_T3)
        self.vol_sigma_lbl.pack(side="left", padx=(2, 0))

        # ── Card: Meta-Labeling (B4) ───────────────────────────────────────────
        _mlc = ctk.CTkFrame(self.controls_side, fg_color=_BG2, corner_radius=8)
        _card_hdr(_mlc, "Meta-Labeling (Win Prob Sizing)")

        self.meta_gate_var = ctk.IntVar(value=0)
        ctk.CTkCheckBox(
            _mlc, text="Enable meta-label gate",
            variable=self.meta_gate_var,
            fg_color=_GRN, hover_color=_GRN2, checkmark_color=_T1,
            text_color=_T1, font=("Arial", 11),
        ).pack(anchor="w", padx=12, pady=(0, 6))

        _p0_row = ctk.CTkFrame(_mlc, fg_color="transparent")
        _p0_row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(_p0_row, text="p₀ (ramp):", font=("Arial", 10),
                     text_color=_T2, width=72).pack(side="left")
        self.meta_p0_lbl = ctk.CTkLabel(
            _p0_row, text="0.50", font=("Arial", 10, "bold"), text_color=_T1, width=36)
        self.meta_p0_lbl.pack(side="left", padx=(0, 4))
        self.meta_p0_slider = ctk.CTkSlider(
            _p0_row, from_=0.3, to=0.85, number_of_steps=55, width=120,
            button_color=_GRN, button_hover_color=_GRN2, progress_color=_GRN,
            command=lambda v: self.meta_p0_lbl.configure(text=f"{v:.2f}"))
        self.meta_p0_slider.set(0.5)
        self.meta_p0_slider.pack(side="left")

        _ps_row = ctk.CTkFrame(_mlc, fg_color="transparent")
        _ps_row.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkLabel(_ps_row, text="p_skip:", font=("Arial", 10),
                     text_color=_T2, width=72).pack(side="left")
        self.meta_p_skip_entry = ctk.CTkEntry(_ps_row, width=70, **_en())
        self.meta_p_skip_entry.insert(0, "0.0")
        self.meta_p_skip_entry.pack(side="left", padx=(2, 0))
        ctk.CTkLabel(_ps_row, text="(0 = disabled)",
                     font=("Arial", 9), text_color=_T3).pack(side="left", padx=(6, 0))

        # ── Card: HMM Regime Gate (C3) ─────────────────────────────────────────
        _hmmc = ctk.CTkFrame(self.controls_side, fg_color=_BG2, corner_radius=8)
        _card_hdr(_hmmc, "HMM Regime Gate (C3)")

        self.hmm_gate_var = ctk.IntVar(value=0)
        ctk.CTkCheckBox(
            _hmmc, text="Enable HMM regime gate",
            variable=self.hmm_gate_var,
            fg_color=_GRN, hover_color=_GRN2, checkmark_color=_T1,
            text_color=_T1, font=("Arial", 11),
        ).pack(anchor="w", padx=12, pady=(0, 6))

        _tau_row = ctk.CTkFrame(_hmmc, fg_color="transparent")
        _tau_row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(_tau_row, text="τ (gate):", font=("Arial", 10),
                     text_color=_T2, width=72).pack(side="left")
        self.hmm_tau_lbl = ctk.CTkLabel(
            _tau_row, text="0.50", font=("Arial", 10, "bold"), text_color=_T1, width=36)
        self.hmm_tau_lbl.pack(side="left", padx=(0, 4))
        self.hmm_tau_slider = ctk.CTkSlider(
            _tau_row, from_=0.0, to=1.0, number_of_steps=100, width=120,
            button_color=_GRN, button_hover_color=_GRN2, progress_color=_GRN,
            command=lambda v: self.hmm_tau_lbl.configure(text=f"{v:.2f}"))
        self.hmm_tau_slider.set(0.5)
        self.hmm_tau_slider.pack(side="left")

        _badge_row = ctk.CTkFrame(_hmmc, fg_color="transparent")
        _badge_row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(_badge_row, text="Regime:", font=("Arial", 10),
                     text_color=_T2, width=72).pack(side="left")
        self.hmm_regime_badge = ctk.CTkLabel(
            _badge_row, text="— (no JSON yet)",
            font=("Arial", 10, "bold"), text_color=_T3)
        self.hmm_regime_badge.pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            _hmmc, text="↻ Refresh Badge",
            **_btn(), width=120, font=("Arial", 10),
            command=self._refresh_regime_badge,
        ).pack(anchor="w", padx=12, pady=(0, 10))

        # ── Card: System Controls ──────────────────────────────────────────────
        _sysc = ctk.CTkFrame(self.controls_side, fg_color=_BG2, corner_radius=8)
        _sysc.pack(fill="x", padx=6, pady=4)
        _card_hdr(_sysc, "System Controls")

        self.run_btn = ctk.CTkButton(
            _sysc, text="▶ CHECK LIVE SENTIMENT",
            fg_color=_GRN, hover_color=_GRN2, text_color=_T1,
            corner_radius=5, font=("Arial", 12, "bold"),
            command=self.run_waterfall_threaded)
        self.run_btn.pack(fill="x", padx=12, pady=(0, 6))

        self.notif_switch = ctk.CTkSwitch(
            _sysc, text="Notifications",
            button_color=_GRN, button_hover_color=_GRN2,
            progress_color=_GRN2, text_color=_T1,
            command=self.toggle_notifications)
        self.notif_switch.pack(anchor="w", padx=12, pady=(0, 4))
        self.notif_switch.select()

        self.backtest_chart_btn_tf1 = ctk.CTkButton(
            _sysc, text="📊 Visual Backtest  TF1",
            **_btn(), font=("Arial", 11),
            command=self.show_backtest_chart)
        self.backtest_chart_btn_tf1.pack(fill="x", padx=12, pady=(0, 4))

        self.backtest_chart_btn_tf2 = ctk.CTkButton(
            _sysc, text="📊 Visual Backtest  TF2",
            **_btn(), font=("Arial", 11),
            command=self.show_backtest_chart_tf2)
        self.backtest_chart_btn_tf2.pack(fill="x", padx=12, pady=(0, 10))

        # ── Card: Live Signals ─────────────────────────────────────────────────
        self.live_signal_frame = ctk.CTkFrame(
            self.controls_side, fg_color=_BG2, corner_radius=8)
        self.live_signal_frame.pack(fill="x", padx=6, pady=4)
        _card_hdr(self.live_signal_frame, "Live Signals — Primary Asset")

        _dual = ctk.CTkFrame(self.live_signal_frame, fg_color=_BG3, corner_radius=6)
        _dual.pack(fill="x", padx=12, pady=(0, 6))
        ctk.CTkLabel(_dual, text="🔗 Alignment",
                     font=("Arial", 10, "bold"), text_color=_T2).pack(pady=(5, 0))
        self.lbl_dual_asset = ctk.CTkLabel(
            _dual, text="—", font=("Arial", 10), text_color=_T3)
        self.lbl_dual_asset.pack()
        self.lbl_dual_entry = ctk.CTkLabel(
            _dual, text="WAITING...",
            font=("Arial", 13, "bold"), text_color="gray")
        self.lbl_dual_entry.pack(pady=(0, 6))

        _sig_row = ctk.CTkFrame(self.live_signal_frame, fg_color="transparent")
        _sig_row.pack(fill="x", padx=12, pady=(0, 8))

        self.tf1_sig_frame = ctk.CTkFrame(
            _sig_row, fg_color=_BG3, corner_radius=6)
        self.tf1_sig_frame.pack(
            side="left", fill="both", expand=True, padx=(0, 3))
        ctk.CTkLabel(self.tf1_sig_frame, text="TF1",
                     font=("Arial", 11, "bold"), text_color=_T2).pack(pady=(5, 1))
        self.lbl_sig_asset1  = ctk.CTkLabel(
            self.tf1_sig_frame, text="— | —", font=("Arial", 9), text_color=_T3)
        self.lbl_sig_asset1.pack()
        self.lbl_sig_scores1 = ctk.CTkLabel(
            self.tf1_sig_frame, text="M: — | S: —", font=("Arial", 9), text_color=_T3)
        self.lbl_sig_scores1.pack()
        self.lbl_sig_entry1  = ctk.CTkLabel(
            self.tf1_sig_frame, text="WAITING",
            font=("Arial", 12, "bold"), text_color="gray")
        self.lbl_sig_entry1.pack(pady=(2, 5))

        ctk.CTkFrame(_sig_row, width=1, fg_color=_BG0
                     ).pack(side="left", fill="y", pady=4)

        self.tf2_sig_frame = ctk.CTkFrame(
            _sig_row, fg_color=_BG3, corner_radius=6)
        self.tf2_sig_frame.pack(
            side="right", fill="both", expand=True, padx=(3, 0))
        ctk.CTkLabel(self.tf2_sig_frame, text="TF2",
                     font=("Arial", 11, "bold"), text_color=_T2).pack(pady=(5, 1))
        self.lbl_sig_asset2  = ctk.CTkLabel(
            self.tf2_sig_frame, text="— | —", font=("Arial", 9), text_color=_T3)
        self.lbl_sig_asset2.pack()
        self.lbl_sig_scores2 = ctk.CTkLabel(
            self.tf2_sig_frame, text="M: — | S: —", font=("Arial", 9), text_color=_T3)
        self.lbl_sig_scores2.pack()
        self.lbl_sig_entry2  = ctk.CTkLabel(
            self.tf2_sig_frame, text="WAITING",
            font=("Arial", 12, "bold"), text_color="gray")
        self.lbl_sig_entry2.pack(pady=(2, 5))

        # ── Status log ────────────────────────────────────────────────────────
        ctk.CTkLabel(self.controls_side, text="STATUS LOG",
                     font=("Arial", 9), text_color=_T3).pack(
            anchor="w", padx=10, pady=(6, 2))
        self.status_box = ctk.CTkTextbox(
            self.controls_side, height=130,
            fg_color=_BG2, text_color=_T1,
            scrollbar_button_color=_BG3)
        self.status_box.pack(fill="x", padx=6, pady=(0, 8))

        self._bind_scroll(self.controls_side)

    # ── Tab: Signal History ────────────────────────────────────────────────────
    def _build_history_tab(self):
        hist_top = ctk.CTkFrame(self.tab_history, fg_color="transparent")
        hist_top.pack(fill="x", padx=10, pady=8)
        ctk.CTkButton(hist_top, text="🔄 Refresh", width=120,
                      **_btn(), command=self.refresh_history).pack(side="left", padx=4)
        ctk.CTkButton(hist_top, text="📥 Export CSV", width=130,
                      **_btn(), command=self.export_history_csv).pack(side="left", padx=4)
        ctk.CTkButton(hist_top, text="🗑 Clear", width=100,
                      fg_color=_RED2, hover_color=_RED, text_color=_T1, corner_radius=5,
                      command=self.clear_history).pack(side="right", padx=4)

        _hf = ctk.CTkFrame(self.tab_history, fg_color=_BG2, corner_radius=6)
        _hf.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        h_cols = ("Time", "Asset", "TF", "Signal", "MTF%", "STF%", "Price", "Conf%")
        self.history_tree = ttk.Treeview(
            _hf, columns=h_cols, show="headings",
            style="Dark.Treeview", selectmode="browse")
        for col, w in zip(h_cols, (150, 100, 50, 170, 80, 80, 100, 65)):
            self.history_tree.heading(
                col, text=col,
                command=lambda c=col: self._sort_tree(self.history_tree, c, False))
            self.history_tree.column(col, width=w, anchor="w", minwidth=40)

        self.history_tree.tag_configure("bull", background="#e8f5e9")
        self.history_tree.tag_configure("bear", background="#ffebee")
        self.history_tree.tag_configure("even", background="#ffffff")
        self.history_tree.tag_configure("odd",  background="#f5f5f5")

        _hsb = ttk.Scrollbar(_hf, orient="vertical",
                             command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=_hsb.set)
        _hsb.pack(side="right", fill="y")
        self.history_tree.pack(fill="both", expand=True, padx=2, pady=2)

    # ── Entry & Exit Mode callback ─────────────────────────────────────────────
    def _on_exit_mode_change(self, value: str):
        """Adjust visible/active fields based on the selected exit strategy."""
        # Partial TP fields: show only for that mode
        if value == "Partial TP":
            self.exec_partial_frame.grid()
        else:
            self.exec_partial_frame.grid_remove()

        # TP % is irrelevant in Reverse-on-Signal mode — the signal IS the exit
        if value == "Reverse on Signal":
            self.exec_tp_entry.configure(state="disabled",
                                         placeholder_text="n/a (signal exit)")
        else:
            self.exec_tp_entry.configure(state="normal", placeholder_text="")

    # ── Tab: Strategy BT ──────────────────────────────────────────────────────
    def _build_strategy_bt_tab(self):
        tab = self.tab_strategy_bt

        # Asset selector bar
        _sb = ctk.CTkFrame(tab, fg_color=_BG3, corner_radius=0, height=34)
        _sb.pack(fill="x")
        _sb.pack_propagate(False)
        ctk.CTkLabel(_sb, text="Asset:", font=("Arial", 10),
                     text_color=_T2).pack(side="left", padx=(10, 4))
        self.sbt_asset_var = ctk.StringVar(value="—")
        self.sbt_asset_menu = ctk.CTkOptionMenu(
            _sb, variable=self.sbt_asset_var,
            values=["—"], width=170, **_om(), font=("Arial", 11))
        self.sbt_asset_menu.pack(side="left")
        ctk.CTkButton(_sb, text="↻", width=30, height=26,
                      **_btn(), font=("Arial", 12),
                      command=self._refresh_sbt_asset_menu
                      ).pack(side="left", padx=(4, 0))
        ctk.CTkLabel(_sb, text="← press ↻ to load assets from header",
                     font=("Arial", 9), text_color=_T3
                     ).pack(side="left", padx=(8, 0))

        # ── Entry & Exit Method panel ──────────────────────────────────────────
        eem = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=8)
        eem.pack(fill="x", padx=10, pady=(8, 4))

        ctk.CTkLabel(eem, text="Entry & Exit Method",
                     font=("Arial", 13, "bold"), text_color=_T1).grid(
            row=0, column=0, columnspan=6, padx=10, pady=(8, 4), sticky="w")
        ctk.CTkLabel(eem, text="applies to: BT  ·  Optimize  ·  Live  ·  Paper",
                     font=("Arial", 9), text_color=_T3).grid(
            row=0, column=6, columnspan=6, padx=(0, 10), pady=(8, 4), sticky="e")

        # Entry Mode
        ctk.CTkLabel(eem, text="Entry Mode:", font=("Arial", 10),
                     text_color=_T2).grid(row=1, column=0, padx=(10, 2), pady=(0, 8), sticky="e")
        self.entry_mode_menu = ctk.CTkOptionMenu(
            eem, values=["MTF Sentiment Crossover", "100% Consensus"],
            width=200, **_om())
        self.entry_mode_menu.set("MTF Sentiment Crossover")
        self.entry_mode_menu.grid(row=1, column=1, columnspan=2, padx=(0, 16), pady=(0, 8), sticky="w")

        # Direction Filter
        ctk.CTkLabel(eem, text="Direction:", font=("Arial", 10),
                     text_color=_T2).grid(row=1, column=3, padx=(0, 2), pady=(0, 8), sticky="e")
        self.sbt_dir_var = ctk.StringVar(value="BOTH")
        ctk.CTkOptionMenu(eem, variable=self.sbt_dir_var,
                          values=["BOTH", "BULL", "BEAR"],
                          width=90, **_om()).grid(row=1, column=4, padx=(0, 16), pady=(0, 8))

        # Exit Strategy segmented button
        ctk.CTkLabel(eem, text="Exit Strategy:", font=("Arial", 10),
                     text_color=_T2).grid(row=1, column=5, padx=(0, 2), pady=(0, 8), sticky="e")
        self.exec_exit_mode_var = ctk.StringVar(value="TP / SL")
        self.exec_exit_seg = ctk.CTkSegmentedButton(
            eem,
            values=["TP / SL", "Reverse on Signal", "Partial TP"],
            variable=self.exec_exit_mode_var,
            command=self._on_exit_mode_change,
            fg_color=_BG3,
            selected_color=_GRN2, selected_hover_color=_GRN,
            unselected_color=_BG3, unselected_hover_color="#d5d5d5",
            text_color=_T1, font=("Arial", 10))
        self.exec_exit_seg.grid(row=1, column=6, columnspan=4, padx=(0, 10), pady=(0, 8), sticky="w")

        # Row 2: TP %, SL %, Leverage
        ctk.CTkLabel(eem, text="TP %:", font=("Arial", 10),
                     text_color=_T2).grid(row=2, column=0, padx=(10, 2), pady=(0, 6), sticky="e")
        self.exec_tp_entry = ctk.CTkEntry(eem, width=65, **_en())
        self.exec_tp_entry.insert(0, "2.0")
        self.exec_tp_entry.grid(row=2, column=1, padx=(0, 10), pady=(0, 6))

        ctk.CTkLabel(eem, text="SL %:", font=("Arial", 10),
                     text_color=_T2).grid(row=2, column=2, padx=(0, 2), pady=(0, 6), sticky="e")
        self.exec_sl_entry = ctk.CTkEntry(eem, width=65, **_en())
        self.exec_sl_entry.insert(0, "1.0")
        self.exec_sl_entry.grid(row=2, column=3, padx=(0, 10), pady=(0, 6))

        ctk.CTkLabel(eem, text="Leverage:", font=("Arial", 10),
                     text_color=_T2).grid(row=2, column=4, padx=(0, 2), pady=(0, 6), sticky="e")
        self.exec_leverage_entry = ctk.CTkEntry(eem, width=48, **_en())
        self.exec_leverage_entry.insert(0, "1")
        self.exec_leverage_entry.grid(row=2, column=5, padx=(0, 10), pady=(0, 6))

        # Row 3: Partial TP fields (hidden by default, shown when "Partial TP" is selected)
        self.exec_partial_frame = ctk.CTkFrame(eem, fg_color="transparent")
        self.exec_partial_frame.grid(row=3, column=5, columnspan=6, padx=(0, 10), pady=(0, 8), sticky="w")
        ctk.CTkLabel(self.exec_partial_frame, text="Trigger at % of TP:",
                     font=("Arial", 10), text_color=_T3).pack(side="left", padx=(0, 4))
        self.exec_partial_trigger = ctk.CTkEntry(self.exec_partial_frame, width=55, **_en())
        self.exec_partial_trigger.insert(0, "50")
        self.exec_partial_trigger.pack(side="left")
        ctk.CTkLabel(self.exec_partial_frame, text="Close % of pos:",
                     font=("Arial", 10), text_color=_T3).pack(side="left", padx=(10, 4))
        self.exec_partial_close = ctk.CTkEntry(self.exec_partial_frame, width=55, **_en())
        self.exec_partial_close.insert(0, "50")
        self.exec_partial_close.pack(side="left")
        self.exec_partial_frame.grid_remove()  # hidden until "Partial TP" is selected

        # Config panel
        cfg = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=8)
        cfg.pack(fill="x", padx=10, pady=(8, 4))

        ctk.CTkLabel(cfg, text="Strategy Backtest",
                     font=("Arial", 13, "bold"),
                     text_color=_T1).grid(
            row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="w")

        self.sbt_info_lbl = ctk.CTkLabel(
            cfg, text="", font=("Arial", 10, "bold"), text_color=_T2)
        self.sbt_info_lbl.grid(row=0, column=2, columnspan=9,
                               padx=(8, 10), pady=(8, 4), sticky="w")

        # Row 1: TF, Candles, Run
        ctk.CTkLabel(cfg, text="TF:", font=("Arial", 10),
                     text_color=_T2).grid(row=1, column=0, padx=(10,2), pady=6, sticky="e")
        self.sbt_tf_var = ctk.StringVar(value="5")
        self.sbt_tf_menu = ctk.CTkOptionMenu(
            cfg, variable=self.sbt_tf_var,
            values=["1", "5", "15", "60", "240", "D", "W", "M", "Aligned"],
            width=80, **_om())
        self.sbt_tf_menu.grid(row=1, column=1, padx=(0,8), pady=6)

        ctk.CTkLabel(cfg, text="Candles:", font=("Arial", 10),
                     text_color=_T2).grid(row=1, column=2, padx=(0,2), pady=6, sticky="e")
        self.sbt_limit_entry = ctk.CTkEntry(cfg, width=70, **_en())
        self.sbt_limit_entry.insert(0, "15000")
        self.sbt_limit_entry.grid(row=1, column=3, padx=(0,8), pady=6)

        self.sbt_run_btn = ctk.CTkButton(
            cfg, text="▶ Run Backtest",
            fg_color=_GRN2, hover_color=_GRN, text_color=_T1, corner_radius=5,
            command=self.run_strategy_backtest_threaded)
        self.sbt_run_btn.grid(row=1, column=4, padx=(0,10), pady=6, sticky="ew")

        # Row 2: fees, capital
        ctk.CTkLabel(cfg, text="Taker Fee %:", font=("Arial", 10),
                     text_color=_T3).grid(row=2, column=0, padx=(10,2), pady=(0,6), sticky="e")
        self.sbt_taker_fee_entry = ctk.CTkEntry(cfg, width=60, **_en())
        self.sbt_taker_fee_entry.insert(0, "0.055")
        self.sbt_taker_fee_entry.grid(row=2, column=1, padx=(0,2), pady=(0,6))
        ctk.CTkButton(cfg, text="↻", width=28, height=24, font=("Arial", 11),
                      **_btn(), command=self.fetch_bybit_fee_rate
                      ).grid(row=2, column=2, padx=(0,6), pady=(0,6))

        ctk.CTkLabel(cfg, text="Capital (USDT):", font=("Arial", 10),
                     text_color=_T3).grid(row=2, column=3, padx=(0,2), pady=(0,6), sticky="e")
        self.sbt_capital_entry = ctk.CTkEntry(cfg, width=80, **_en())
        self.sbt_capital_entry.insert(0, "1000")
        self.sbt_capital_entry.grid(row=2, column=4, padx=(0,2), pady=(0,6))
        ctk.CTkButton(cfg, text="↻", width=28, height=24, font=("Arial", 11),
                      **_btn(), command=self.fetch_bybit_balance
                      ).grid(row=2, column=5, padx=(0,8), pady=(0,6))

        self.sbt_funding_var = ctk.IntVar(value=0)
        ctk.CTkCheckBox(cfg, text="Include Funding Rate",
                        variable=self.sbt_funding_var, font=("Arial", 10),
                        fg_color=_GRN, hover_color=_GRN2,
                        text_color=_T1).grid(
            row=2, column=6, columnspan=3, padx=(0,10), pady=(0,6), sticky="w")

        # Row 3: Compound Capital
        self.sbt_compound_var = ctk.IntVar(value=0)
        ctk.CTkCheckBox(cfg, text="Compound Capital",
                        variable=self.sbt_compound_var, font=("Arial", 10),
                        fg_color=_GRN, hover_color=_GRN2,
                        text_color=_T1).grid(
            row=3, column=0, columnspan=3, padx=(10, 4), pady=(0, 8), sticky="w")

        # Auto-Optimize panel
        opt = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=8)
        opt.pack(fill="x", padx=10, pady=(0, 4))

        ctk.CTkLabel(opt, text="Auto-Optimize TP/SL",
                     font=("Arial", 12, "bold"), text_color=_GRN).grid(
            row=0, column=0, columnspan=10, padx=10, pady=(8, 2), sticky="w")

        for side, col_off in [("TP", 0), ("SL", 6)]:
            prefix = f"opt_{'tp' if side == 'TP' else 'sl'}"
            ctk.CTkLabel(opt, text=f"{side} Min%:", font=("Arial", 10),
                         text_color=_T2).grid(row=1, column=col_off+0, padx=(10,2), pady=4, sticky="e")
            e_min = ctk.CTkEntry(opt, width=52, **_en())
            e_min.insert(0, "0.4" if side == "TP" else "0.3")
            e_min.grid(row=1, column=col_off+1, padx=(0,4), pady=4)
            setattr(self, f"{prefix}_min", e_min)

            ctk.CTkLabel(opt, text="Max%:", font=("Arial", 10),
                         text_color=_T2).grid(row=1, column=col_off+2, padx=(0,2), pady=4, sticky="e")
            e_max = ctk.CTkEntry(opt, width=52, **_en())
            e_max.insert(0, "4.0" if side == "TP" else "1.0")
            e_max.grid(row=1, column=col_off+3, padx=(0,4), pady=4)
            setattr(self, f"{prefix}_max", e_max)

            ctk.CTkLabel(opt, text="Step%:", font=("Arial", 10),
                         text_color=_T2).grid(row=1, column=col_off+4, padx=(0,2), pady=4, sticky="e")
            e_step = ctk.CTkEntry(opt, width=52, **_en())
            e_step.insert(0, "0.1")
            e_step.grid(row=1, column=col_off+5,
                        padx=(0, 10 if side == "SL" else 14), pady=4)
            setattr(self, f"{prefix}_step", e_step)

        ctk.CTkLabel(opt, text="Metric:", font=("Arial", 10),
                     text_color=_T2).grid(row=2, column=0, padx=(10,2), pady=(2,8), sticky="e")
        self.opt_metric_var = ctk.StringVar(value="Best Return / Min Drawdown")
        ctk.CTkOptionMenu(
            opt, variable=self.opt_metric_var,
            values=["Best Return / Min Drawdown", "Expected Value",
                    "Profit Factor", "Win Rate", "Net P&L"],
            width=185, **_om()).grid(
            row=2, column=1, columnspan=3, padx=(0,14), pady=(2,8), sticky="w")

        self.opt_run_btn = ctk.CTkButton(
            opt, text="Find Best TP/SL",
            fg_color=_GRN2, hover_color=_GRN, text_color=_T1, corner_radius=5,
            command=self.run_sbt_optimize_threaded)
        self.opt_run_btn.grid(row=2, column=4, columnspan=4,
                              padx=(0,10), pady=(2,8), sticky="ew")

        self.opt_progress_lbl = ctk.CTkLabel(
            opt, text="", font=("Arial", 10), text_color=_T3)
        self.opt_progress_lbl.grid(row=2, column=8, columnspan=2,
                                    padx=4, pady=(2,8), sticky="w")

        ctk.CTkLabel(opt, text="Max DD%:", font=("Arial", 10),
                     text_color=_T2).grid(row=2, column=10, padx=(10,2), pady=(2,8), sticky="e")
        self.opt_max_dd_entry = ctk.CTkEntry(opt, width=55, **_en())
        self.opt_max_dd_entry.insert(0, "7")
        self.opt_max_dd_entry.grid(row=2, column=11, padx=(0,10), pady=(2,8))

        # Results / stats — large Treeview table (expands to fill remaining space)
        self.opt_results_frame = ctk.CTkFrame(
            tab, fg_color=_BG1, corner_radius=6,
            border_width=1, border_color=_BG3)
        self.opt_results_frame.pack(fill="both", expand=True,
                                    padx=10, pady=(0, 8))

        _orh = ctk.CTkFrame(self.opt_results_frame, fg_color=_BG3,
                            corner_radius=0, height=34)
        _orh.pack(fill="x")
        _orh.pack_propagate(False)
        ctk.CTkLabel(_orh, text="Optimization Results",
                     font=("Arial", 11, "bold"), text_color=_T2
                     ).pack(side="left", padx=14, pady=8)

        _opt_cols = ("Dir", "TP %", "SL %", "Trades",
                     "Win Rate", "P.Factor", "Net %", "Max DD %", "EV / trade")
        _opt_tree = ttk.Treeview(
            self.opt_results_frame, columns=_opt_cols,
            show="headings", style="OptResult.Treeview")
        for col, w, anch in zip(
            _opt_cols,
            (80, 80, 80, 90, 100, 100, 110, 110, 120),
            ("w", "e", "e", "e",  "e",  "e",  "e",  "e",  "e"),
        ):
            _opt_tree.heading(col, text=col)
            _opt_tree.column(col, width=w, anchor=anch, minwidth=60, stretch=True)

        _opt_tree.tag_configure("pos", background="#e8f5e9", foreground="#1b5e20")
        _opt_tree.tag_configure("neg", background="#ffebee", foreground="#b71c1c")
        _opt_tree.pack(fill="both", expand=True, padx=4, pady=(0, 4))

        _opt_err = ctk.CTkLabel(
            self.opt_results_frame, text="",
            font=("Arial", 11), text_color=_T1, justify="left")

        self.opt_results_lbl = _OptResultsProxy(_opt_tree, _opt_err)

        self.sbt_stats_frame = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=6)
        self.sbt_stats_frame.pack(fill="x", padx=10, pady=(0, 4))
        self.sbt_stats_lbl = ctk.CTkLabel(
            self.sbt_stats_frame, text="Run a backtest to see results.",
            font=("Arial", 11), text_color=_T3)
        self.sbt_stats_lbl.pack(pady=6, padx=10, anchor="w")

    # ── Tab: Live Trades ───────────────────────────────────────────────────────
    def _build_live_trades_tab(self):
        tab = self.tab_live_trades

        # ── Control bar ───────────────────────────────────────────────────────
        ctrl = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=8)
        ctrl.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(ctrl, text="Σύμβολο (κενό=όλα):", font=("Arial", 10),
                     text_color=_T2).grid(row=0, column=0, padx=(10,2), pady=8, sticky="e")
        self.lt_symbol_entry = ctk.CTkEntry(ctrl, width=110, **_en())
        self.lt_symbol_entry.grid(row=0, column=1, padx=(0,10), pady=8)
        ctk.CTkLabel(ctrl, text="Limit ιστορικό:", font=("Arial", 10),
                     text_color=_T2).grid(row=0, column=2, padx=(0,2), pady=8, sticky="e")
        self.lt_limit_entry = ctk.CTkEntry(ctrl, width=60, **_en())
        self.lt_limit_entry.insert(0, "200")
        self.lt_limit_entry.grid(row=0, column=3, padx=(0,10), pady=8)
        ctk.CTkButton(ctrl, text="↻ Θέσεις", width=100, **_btn(),
                      command=self.refresh_live_positions
                      ).grid(row=0, column=4, padx=(0,6), pady=8)
        ctk.CTkButton(ctrl, text="↻ Ιστορικό", width=110, **_btn(),
                      command=self.fetch_live_trades
                      ).grid(row=0, column=5, padx=(0,6), pady=8)
        ctk.CTkButton(ctrl, text="⬇ Export CSV", width=115, **_btn(),
                      command=self.export_live_trades_csv
                      ).grid(row=0, column=6, padx=(0,12), pady=8)
        self.lt_auto_var = ctk.IntVar(value=1)
        ctk.CTkCheckBox(ctrl, text="Auto-refresh (live)", variable=self.lt_auto_var,
                        font=("Arial", 10), fg_color=_GRN, hover_color=_GRN2,
                        text_color=_T1).grid(row=0, column=7, padx=(0,12), pady=8, sticky="w")

        # ── Open Positions section ────────────────────────────────────────────
        pos_hdr = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=6)
        pos_hdr.pack(fill="x", padx=10, pady=(4, 0))
        ctk.CTkLabel(pos_hdr, text="📍  ΑΝΟΙΧΤΕΣ ΘΕΣΕΙΣ",
                     font=("Arial", 11, "bold"), text_color=_GRN).pack(
            side="left", padx=10, pady=4)
        self.lt_close_pos_btn = ctk.CTkButton(
            pos_hdr, text="🔴 Κλείσε Επιλεγμένη",
            width=155, height=26, corner_radius=5,
            fg_color=_RED, hover_color=_RED2,
            text_color="#ffffff", font=("Arial", 9, "bold"),
            command=self._close_lt_position)
        self.lt_close_pos_btn.pack(side="left", padx=(6, 0), pady=4)
        self.lt_pos_updated_lbl = ctk.CTkLabel(
            pos_hdr, text="—  πάτα ↻ Θέσεις ή ενεργοποίησε Live",
            font=("Arial", 10), text_color=_T3)
        self.lt_pos_updated_lbl.pack(side="right", padx=10, pady=4)

        self.lt_pos_summary_lbl = ctk.CTkLabel(
            tab, text="", font=("Arial", 10), text_color=_T3)
        self.lt_pos_summary_lbl.pack(anchor="w", padx=14, pady=(2, 0))

        _pos_frame = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=6)
        _pos_frame.pack(fill="x", padx=10, pady=(2, 6))

        pos_cols = ("#", "Asset", "Dir", "Lev", "Margin",
                    "Entry", "Mark", "Gross PnL", "Gross %",
                    "Net (est.)", "Net %", "TP", "SL")
        self.lt_pos_tree = ttk.Treeview(
            _pos_frame, columns=pos_cols, show="headings",
            style="Dark.Treeview", selectmode="browse", height=4)
        for col, w in zip(pos_cols, (30, 95, 55, 45, 88, 88, 90, 85, 62, 90, 62, 82, 82)):
            self.lt_pos_tree.heading(col, text=col)
            self.lt_pos_tree.column(col, width=w, anchor="w", minwidth=30)
        self.lt_pos_tree.tag_configure("profit",  background="#e8f5e9")
        self.lt_pos_tree.tag_configure("loss",    background="#ffebee")
        self.lt_pos_tree.tag_configure("neutral", background="#f5f5f5")
        self.lt_pos_tree.tag_configure("empty",   background="#f5f5f5")
        _pos_sb = ttk.Scrollbar(_pos_frame, orient="vertical",
                                command=self.lt_pos_tree.yview)
        self.lt_pos_tree.configure(yscrollcommand=_pos_sb.set)
        _pos_sb.pack(side="right", fill="y")
        self.lt_pos_tree.pack(fill="x", padx=2, pady=2)

        # ── Closed Trades section ─────────────────────────────────────────────
        hist_hdr = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=6)
        hist_hdr.pack(fill="x", padx=10, pady=(4, 0))
        ctk.CTkLabel(hist_hdr, text="📋  ΙΣΤΟΡΙΚΟ TRADES (κλειστές θέσεις)",
                     font=("Arial", 11, "bold"), text_color=_T2).pack(
            side="left", padx=10, pady=4)

        self.lt_summary_lbl = ctk.CTkLabel(
            tab, text="— Πάτα ↻ Ιστορικό για φόρτωση —",
            font=("Arial", 11), text_color=_T3)
        self.lt_summary_lbl.pack(pady=(2, 0))

        _lf = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=6)
        _lf.pack(fill="both", expand=True, padx=10, pady=(4, 8))

        lt_cols = ("#", "Close Time", "Asset", "Dir", "Lev",
                   "Size (USDT)", "Entry", "Exit",
                   "Gross P&L", "Fees (est)", "Net P&L", "Net P&L %")
        self.lt_tree = ttk.Treeview(
            _lf, columns=lt_cols, show="headings",
            style="Dark.Treeview", selectmode="browse")
        for col, w in zip(lt_cols, (30, 140, 100, 65, 60, 100, 95, 95, 90, 85, 90, 80)):
            self.lt_tree.heading(
                col, text=col,
                command=lambda c=col: self._sort_tree(self.lt_tree, c, False))
            self.lt_tree.column(col, width=w, anchor="w", minwidth=30)
        self.lt_tree.tag_configure("profit", background="#e8f5e9")
        self.lt_tree.tag_configure("loss",   background="#ffebee")
        self.lt_tree.tag_configure("even",   background="#ffffff")
        self.lt_tree.tag_configure("odd",    background="#f5f5f5")
        _lt_sb = ttk.Scrollbar(_lf, orient="vertical",
                               command=self.lt_tree.yview)
        self.lt_tree.configure(yscrollcommand=_lt_sb.set)
        _lt_sb.pack(side="right", fill="y")
        self.lt_tree.pack(fill="both", expand=True, padx=2, pady=2)

    # ── Benchmark info bar helpers ────────────────────────────────────────────
    def _refresh_benchmark_bar(self) -> None:
        """Update the ETF benchmark label for the first asset in asset_entry."""
        assets = self.get_asset_list()
        if not assets:
            self._bench_label.configure(text="—", text_color=_T3)
            return
        symbol = assets[0]
        self._bench_label.configure(text="resolving…", text_color=_T3)

        def _resolve():
            import relative_strength as _rsr
            info = _rsr.resolve_benchmark(symbol)
            if info.source == "override":
                display = f"{info.etf}  (manual override)"
                color   = "#1565c0"
            elif info.source == "sector":
                display = f"{info.etf}  ({info.detail} — auto)"
                color   = _T2
            else:
                display = f"{info.etf}  (fallback)"
                color   = _T3
            text = f"{symbol}: {display}"
            self.after(0, lambda t=text, c=color:
                       self._bench_label.configure(text=t, text_color=c))

        import threading
        threading.Thread(target=_resolve, daemon=True).start()

    def _open_benchmark_change_dialog(self) -> None:
        """Modal dialog to set a permanent ETF override for the first asset."""
        import relative_strength as _rsr
        assets = self.get_asset_list()
        if not assets:
            return
        symbol  = assets[0]
        current = _rsr.resolve_benchmark(symbol).etf

        modal = ctk.CTkToplevel(self)
        modal.title(f"ETF Benchmark — {symbol}")
        modal.geometry("320x140")
        modal.resizable(False, False)
        modal.grab_set()

        ctk.CTkLabel(modal, text=f"ETF benchmark for {symbol}:",
                     font=("Arial", 11), text_color=_T1).pack(pady=(18, 4))

        entry = ctk.CTkEntry(modal, width=180, font=("Arial", 12), **_en())
        entry.insert(0, current)
        entry.select_range(0, "end")
        entry.focus()
        entry.pack(pady=(0, 14))

        def _confirm():
            val = entry.get().strip().upper()
            if val:
                _rsr.set_override(symbol, val)
                self._refresh_benchmark_bar()
            modal.destroy()

        entry.bind("<Return>", lambda _e: _confirm())
        ctk.CTkButton(modal, text="Save", width=100,
                      fg_color=_GRN, hover_color=_GRN2, text_color=_T1,
                      font=("Arial", 11, "bold"),
                      command=_confirm).pack()

    # ── Waterfall rule row ────────────────────────────────────────────────────
    def add_rule_ui(self, saved_data=None):
        row = ctk.CTkFrame(self.rules_container, fg_color=_BG3, corner_radius=4)
        row.pack(fill="x", padx=4, pady=2)

        logic_var  = ctk.StringVar(value="AND")
        sync_var   = ctk.IntVar(value=0)
        locked_var = ctk.IntVar(value=0)
        live_var   = ctk.IntVar(value=0)
        scope_var  = ctk.StringVar(value="BOTH")
        source_var = ctk.StringVar(value="Close")

        # ── Top line: indicator settings ──────────────────────────────────────
        _top = ctk.CTkFrame(row, fg_color="transparent")
        _top.pack(fill="x", padx=2, pady=(4, 1))

        active_cb = ctk.CTkCheckBox(_top, text="", width=32,
                                     checkbox_width=16, checkbox_height=16,
                                     fg_color=_GRN, hover_color=_GRN2,
                                     checkmark_color=_T1)
        active_cb.select()
        active_cb.pack(side="left", padx=(5, 3))

        tf = ctk.CTkOptionMenu(_top, values=_TF_VALUES, width=58, **_om())
        tf.pack(side="left", padx=3)

        ind = ctk.CTkOptionMenu(_top, values=_IND_VALUES, width=118, **_om())
        ind.pack(side="left", padx=3)

        params = ctk.CTkEntry(_top, placeholder_text="Params", width=78, **_en())
        params.pack(side="left", padx=3)

        # Auto-fill defaults when the indicator changes
        def _ind_changed(name, _p=params):
            _p.delete(0, "end")
            _p.insert(0, _IND_DEFAULT_PARAMS.get(name, ""))
        ind.configure(command=_ind_changed)

        op = ctk.CTkOptionMenu(_top, values=[">", "<", "=="], width=58, **_om())
        op.pack(side="left", padx=3)

        val = ctk.CTkEntry(_top, placeholder_text="Value", width=68, **_en())
        val.pack(side="left", padx=3)

        ctk.CTkButton(_top, text="✕", width=26, height=26,
                      fg_color=_RED2, hover_color=_RED, text_color=_T1,
                      command=lambda r=row: self.remove_rule(r)
                      ).pack(side="right", padx=(3, 5))

        signal_label = ctk.CTkLabel(_top, text="—", width=76,
                                    font=("Arial", 11, "bold"), text_color=_T3)
        signal_label.pack(side="right", padx=3)

        # ── Bottom line: advanced options ─────────────────────────────────────
        _bot = ctk.CTkFrame(row, fg_color="transparent")
        _bot.pack(fill="x", padx=8, pady=(0, 5))

        ctk.CTkLabel(_bot, text="Logic:", font=("Arial", 10),
                     text_color=_T3, width=38).pack(side="left")
        ctk.CTkOptionMenu(_bot, values=["AND", "OR"], variable=logic_var,
                          width=62, height=22, **_om(),
                          font=("Arial", 10)).pack(side="left", padx=(0, 10))

        for _lbl_text, _var in [("Sync", sync_var), ("Lock", locked_var), ("Live", live_var)]:
            ctk.CTkCheckBox(_bot, text=_lbl_text, variable=_var,
                            fg_color=_GRN, hover_color=_GRN2,
                            checkmark_color=_T1, text_color=_T2,
                            checkbox_width=14, checkbox_height=14,
                            width=60, font=("Arial", 10)
                            ).pack(side="left", padx=(0, 6))

        ctk.CTkLabel(_bot, text="Scope:", font=("Arial", 10),
                     text_color=_T3, width=42).pack(side="left", padx=(6, 0))
        ctk.CTkSegmentedButton(_bot, values=["BOTH", "TF1", "TF2", "MTF"],
                               variable=scope_var,
                               width=190, height=22,
                               font=("Arial", 10)).pack(side="left", padx=(2, 0))

        ctk.CTkLabel(_bot, text="Src:", font=("Arial", 10),
                     text_color=_T3, width=28).pack(side="left", padx=(8, 0))
        ctk.CTkOptionMenu(_bot, values=["Close", "Open", "High", "Low", "HL2", "HLC3", "OHLC4"],
                          variable=source_var, width=74, height=22, **_om(),
                          font=("Arial", 10)).pack(side="left", padx=(2, 0))

        if saved_data:
            if saved_data.get("active", 1) == 1:
                active_cb.select()
            else:
                active_cb.deselect()
            tf.set(saved_data.get("tf",    "15"))
            _ind_name = saved_data.get("ind", "RSI")
            ind.set(_ind_name)
            _raw_params = saved_data.get("params", "")
            if not _raw_params:
                _raw_params = _IND_DEFAULT_PARAMS.get(_ind_name, "")
            params.delete(0, "end")
            params.insert(0, _raw_params)
            op.set(saved_data.get("op",    ">"))
            val.delete(0, "end")
            val.insert(0, saved_data.get("val",   "0"))
            logic_var.set(saved_data.get("logic", "AND"))
            sync_var.set(saved_data.get("sync",    0))
            locked_var.set(saved_data.get("locked", 0))
            live_var.set(saved_data.get("live",    0))
            scope_var.set(saved_data.get("scope", "BOTH"))
            source_var.set(saved_data.get("source", "Close"))
        else:
            # Fresh row: show the default params for the initial indicator
            params.insert(0, _IND_DEFAULT_PARAMS.get("RSI", "14"))

        self.rules_list.append({
            "active": active_cb,
            "tf":     tf,
            "ind":    ind,
            "params": params,
            "op":     op,
            "val":    val,
            "logic":  logic_var,
            "sync":   sync_var,
            "locked": locked_var,
            "live":   live_var,
            "scope":  scope_var,
            "source": source_var,
            "signal_label": signal_label,
            "frame":  row,
        })

    def remove_rule(self, frame):
        for rule in self.rules_list:
            if rule["frame"] == frame:
                rule["frame"].destroy()
                self.rules_list.remove(rule)
                break

    # ── Gate rule row ──────────────────────────────────────────────────────────
    def add_gate_rule_ui(self, saved_data=None):
        row = ctk.CTkFrame(self.gate_rules_container, fg_color=_BG3, corner_radius=4)
        row.pack(fill="x", padx=4, pady=2)

        logic_var   = ctk.StringVar(value="AND")
        gate_tf_var = ctk.StringVar(value="5")
        dir_var     = ctk.StringVar(value="BOTH")
        source_var  = ctk.StringVar(value="Close")

        ctk.CTkButton(row, text="✕", width=26, height=26,
                      fg_color=_RED2, hover_color=_RED, text_color=_T1,
                      command=lambda r=row: self.remove_gate_rule(r)
                      ).pack(side="right", padx=(3, 5))

        signal_label = ctk.CTkLabel(row, text="—", width=76,
                                    font=("Arial", 11, "bold"), text_color=_T3)
        signal_label.pack(side="right", padx=3)

        ctk.CTkButton(
            row, text="⚙", width=26, height=26,
            fg_color=_BG2, hover_color="#d5d5d5", text_color=_T2,
            command=lambda lv=logic_var, gtv=gate_tf_var, dv=dir_var:
                self._open_gate_advanced_modal(lv, gtv, dv)
        ).pack(side="right", padx=3)

        active_cb = ctk.CTkCheckBox(row, text="", width=32,
                                     checkbox_width=16, checkbox_height=16,
                                     fg_color=_GRN, hover_color=_GRN2,
                                     checkmark_color=_T1)
        active_cb.select()
        active_cb.pack(side="left", padx=(5, 3))

        tf = ctk.CTkOptionMenu(row, values=_TF_VALUES, width=58, **_om())
        tf.pack(side="left", padx=3)

        ind = ctk.CTkOptionMenu(row, values=_IND_VALUES, width=118, **_om())
        ind.pack(side="left", padx=3)

        params = ctk.CTkEntry(row, placeholder_text="Params", width=78, **_en())
        params.pack(side="left", padx=3)

        # Auto-fill defaults when the indicator changes
        def _gate_ind_changed(name, _p=params):
            _p.delete(0, "end")
            _p.insert(0, _IND_DEFAULT_PARAMS.get(name, ""))
        ind.configure(command=_gate_ind_changed)

        op = ctk.CTkOptionMenu(row, values=[">", "<", "=="], width=58, **_om())
        op.pack(side="left", padx=3)

        val = ctk.CTkEntry(row, placeholder_text="Value", width=68, **_en())
        val.pack(side="left", padx=3)

        ctk.CTkLabel(row, text="Src:", font=("Arial", 10),
                     text_color=_T3, width=28).pack(side="left", padx=(6, 0))
        ctk.CTkOptionMenu(row, values=["Close", "Open", "High", "Low", "HL2", "HLC3", "OHLC4"],
                          variable=source_var, width=74, height=26, **_om(),
                          font=("Arial", 10)).pack(side="left", padx=(2, 3))

        if saved_data:
            if saved_data.get("active", 1) == 1:
                active_cb.select()
            else:
                active_cb.deselect()
            tf.set(saved_data.get("tf",         "15"))
            _ind_name = saved_data.get("ind", "RSI")
            ind.set(_ind_name)
            _raw_params = saved_data.get("params", "")
            if not _raw_params:
                _raw_params = _IND_DEFAULT_PARAMS.get(_ind_name, "")
            params.delete(0, "end")
            params.insert(0, _raw_params)
            op.set(saved_data.get("op",         ">"))
            val.delete(0, "end")
            val.insert(0, saved_data.get("val",     "0"))
            logic_var.set(saved_data.get("logic",    "AND"))
            gate_tf_var.set(saved_data.get("gate_tf", "5"))
            dir_var.set(saved_data.get("direction",   "BOTH"))
            source_var.set(saved_data.get("source",   "Close"))
        else:
            params.insert(0, _IND_DEFAULT_PARAMS.get("RSI", "14"))

        self.gate_rules_list.append({
            "active":    active_cb,
            "tf":        tf,
            "ind":       ind,
            "params":    params,
            "op":        op,
            "val":       val,
            "logic":     logic_var,
            "gate_tf":   gate_tf_var,
            "direction": dir_var,
            "source":    source_var,
            "signal_label": signal_label,
            "frame":     row,
        })

    def remove_gate_rule(self, frame):
        for rule in self.gate_rules_list:
            if rule["frame"] == frame:
                rule["frame"].destroy()
                self.gate_rules_list.remove(rule)
                break

    # ── MTF Behavior rule row ─────────────────────────────────────────────────
    def add_mtf_behavior_rule_ui(self, saved_data=None):
        row = ctk.CTkFrame(self.mtf_bhv_container, fg_color=_BG3, corner_radius=4)
        row.pack(fill="x", padx=4, pady=2)

        logic_var = ctk.StringVar(value="AND")

        ctk.CTkButton(row, text="✕", width=26, height=26,
                      fg_color=_RED2, hover_color=_RED, text_color=_T1,
                      command=lambda r=row: self.remove_mtf_behavior_rule(r)
                      ).pack(side="right", padx=(3, 5))

        signal_label = ctk.CTkLabel(row, text="—", width=76,
                                    font=("Arial", 11, "bold"), text_color=_T3)
        signal_label.pack(side="right", padx=3)

        ctk.CTkButton(
            row, text="⚙", width=26, height=26,
            fg_color=_BG2, hover_color="#d5d5d5", text_color=_T2,
            command=lambda lv=logic_var: self._open_mtf_advanced_modal(lv)
        ).pack(side="right", padx=3)

        active_cb = ctk.CTkCheckBox(row, text="", width=32,
                                     checkbox_width=16, checkbox_height=16,
                                     fg_color=_GRN, hover_color=_GRN2,
                                     checkmark_color=_T1)
        active_cb.select()
        active_cb.pack(side="left", padx=(5, 3))

        tf = ctk.CTkOptionMenu(row, values=_TF_VALUES, width=58, **_om())
        tf.pack(side="left", padx=3)

        direction = ctk.CTkOptionMenu(row, values=["BULL", "BEAR"], width=90, **_om())
        direction.pack(side="left", padx=3)

        threshold = ctk.CTkEntry(row, placeholder_text="e.g. 40", width=88, **_en())
        threshold.pack(side="left", padx=3)

        min_crosses = ctk.CTkEntry(row, placeholder_text="N", width=60, **_en())
        min_crosses.pack(side="left", padx=3)

        lookback = ctk.CTkEntry(row, placeholder_text="M", width=75, **_en())
        lookback.pack(side="left", padx=3)

        if saved_data:
            if saved_data.get("active", 1) == 1:
                active_cb.select()
            else:
                active_cb.deselect()
            tf.set(saved_data.get("tf",        "1"))
            direction.set(saved_data.get("direction", "BULL"))
            threshold.delete(0, "end")
            threshold.insert(0, saved_data.get("threshold",   "40"))
            min_crosses.delete(0, "end")
            min_crosses.insert(0, saved_data.get("min_crosses", "2"))
            lookback.delete(0, "end")
            lookback.insert(0, saved_data.get("lookback",     "50"))
            logic_var.set(saved_data.get("logic", "AND"))
        else:
            threshold.insert(0, "40")
            min_crosses.insert(0, "2")
            lookback.insert(0, "50")

        self.mtf_behavior_rules_list.append({
            "active":      active_cb,
            "tf":          tf,
            "direction":   direction,
            "threshold":   threshold,
            "min_crosses": min_crosses,
            "lookback":    lookback,
            "logic":       logic_var,
            "signal_label": signal_label,
            "frame":       row,
        })

    def remove_mtf_behavior_rule(self, frame):
        for rule in self.mtf_behavior_rules_list:
            if rule["frame"] == frame:
                rule["frame"].destroy()
                self.mtf_behavior_rules_list.remove(rule)
                break

    # ── Advanced modals ────────────────────────────────────────────────────────
    def _open_rule_advanced_modal(self, logic_var, sync_var, locked_var, live_var, scope_var):
        modal = ctk.CTkToplevel(self)
        modal.title("Waterfall Rule — Advanced")
        modal.geometry("310x320")
        modal.resizable(False, False)
        modal.configure(fg_color=_BG1)
        modal.grab_set()
        modal.lift()

        ctk.CTkLabel(modal, text="Advanced Parameters",
                     font=("Arial", 13, "bold"),
                     text_color=_T1).pack(anchor="w", pady=(14, 8), padx=16)

        card = ctk.CTkFrame(modal, fg_color=_BG2, corner_radius=8)
        card.pack(fill="x", padx=16, pady=(0, 10))

        _lr = ctk.CTkFrame(card, fg_color="transparent")
        _lr.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(_lr, text="Logic:", font=("Arial", 11),
                     text_color=_T2, width=80).pack(side="left")
        ctk.CTkOptionMenu(_lr, values=["AND", "OR"], variable=logic_var,
                          width=100, **_om()).pack(side="left")

        for text, var in [("Sync (cross-asset)", sync_var),
                          ("Lock (do not reset)", locked_var),
                          ("Live bar (real-time eval)", live_var)]:
            ctk.CTkCheckBox(card, text=text, variable=var,
                            fg_color=_GRN, hover_color=_GRN2,
                            text_color=_T1, checkmark_color=_T1
                            ).pack(anchor="w", padx=12, pady=4)

        _sr = ctk.CTkFrame(card, fg_color="transparent")
        _sr.pack(fill="x", padx=12, pady=(8, 6))
        ctk.CTkLabel(_sr, text="Scope:", font=("Arial", 11),
                     text_color=_T2, width=80).pack(side="left")
        ctk.CTkSegmentedButton(_sr, values=["BOTH", "TF1", "TF2", "MTF"],
                               variable=scope_var, width=200).pack(side="left")

        ctk.CTkFrame(card, height=6, fg_color="transparent").pack()

        ctk.CTkButton(modal, text="Close", width=120, **_btn(),
                      command=modal.destroy).pack(pady=(0, 14))

    def _open_gate_advanced_modal(self, logic_var, gate_tf_var, dir_var):
        modal = ctk.CTkToplevel(self)
        modal.title("Gate Rule — Advanced")
        modal.geometry("310x230")
        modal.resizable(False, False)
        modal.configure(fg_color=_BG1)
        modal.grab_set()
        modal.lift()

        ctk.CTkLabel(modal, text="Advanced Gate Parameters",
                     font=("Arial", 13, "bold"),
                     text_color=_T1).pack(anchor="w", pady=(14, 8), padx=16)

        card = ctk.CTkFrame(modal, fg_color=_BG2, corner_radius=8)
        card.pack(fill="x", padx=16, pady=(0, 10))

        for label, var, vals in [
            ("Logic:",     logic_var,   ["AND", "OR"]),
            ("Gate TF:",   gate_tf_var, _TF_VALUES),
            ("Direction:", dir_var,     ["BOTH", "BULL", "BEAR"]),
        ]:
            _r = ctk.CTkFrame(card, fg_color="transparent")
            _r.pack(fill="x", padx=12, pady=5)
            ctk.CTkLabel(_r, text=label, font=("Arial", 11),
                         text_color=_T2, width=90).pack(side="left")
            ctk.CTkOptionMenu(_r, values=vals, variable=var,
                              width=110, **_om()).pack(side="left")

        ctk.CTkFrame(card, height=4, fg_color="transparent").pack()

        ctk.CTkButton(modal, text="Close", width=120, **_btn(),
                      command=modal.destroy).pack(pady=(0, 14))

    def _open_mtf_advanced_modal(self, logic_var):
        modal = ctk.CTkToplevel(self)
        modal.title("MTF Behavior Rule — Advanced")
        modal.geometry("280x160")
        modal.resizable(False, False)
        modal.configure(fg_color=_BG1)
        modal.grab_set()
        modal.lift()

        ctk.CTkLabel(modal, text="Advanced Parameters",
                     font=("Arial", 13, "bold"),
                     text_color=_T1).pack(anchor="w", pady=(14, 8), padx=16)

        card = ctk.CTkFrame(modal, fg_color=_BG2, corner_radius=8)
        card.pack(fill="x", padx=16, pady=(0, 10))

        _r = ctk.CTkFrame(card, fg_color="transparent")
        _r.pack(fill="x", padx=12, pady=(10, 10))
        ctk.CTkLabel(_r, text="Logic:", font=("Arial", 11),
                     text_color=_T2, width=80).pack(side="left")
        ctk.CTkOptionMenu(_r, values=["AND", "OR"], variable=logic_var,
                          width=100, **_om()).pack(side="left")

        ctk.CTkButton(modal, text="Close", width=120, **_btn(),
                      command=modal.destroy).pack(pady=(0, 14))

    # ── Strategy persistence ──────────────────────────────────────────────────
    def refresh_strategy_list(self):
        files = _list_strategies()
        if not files:
            self.strategy_selector.configure(values=["No saved strats"])
            self.strategy_var.set("No saved strats")
        else:
            self.strategy_selector.configure(values=files)
            if self.strategy_var.get() not in files:
                self.strategy_var.set(files[0])
    def get_selected_date(self):
        raw = self._date_var.get().strip()
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw, fmt).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                continue
        return raw

    def _nav_date(self, days: int):
        """Shift the backtest date by ±days."""
        raw = self.datetime_entry.get().strip()
        dt = None
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(raw, fmt)
                break
            except ValueError:
                continue
        if dt is None:
            dt = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        dt += timedelta(days=days)
        self._date_var.set(dt.strftime("%Y-%m-%d %H:%M"))

    def _set_quick_date(self, choice: str):
        """Jump the backtest date to a preset offset from today."""
        _offsets = {
            "Today": 0, "-1 Day": -1, "-1 Week": -7,
            "-1 Month": -30, "-3 Months": -91,
            "-6 Months": -182, "-1 Year": -365,
        }
        if choice not in _offsets:
            return
        dt = datetime.now() + timedelta(days=_offsets[choice])
        self._date_var.set(dt.strftime("%Y-%m-%d 00:00"))
        self._date_preset_menu.set("Quick…")

    def update_status(self, text):
        try:
            self.status_box.configure(state="normal")
            self.status_box.delete("0.0", "end")
            self.status_box.insert("0.0", text)
            self.status_box.configure(state="disabled")
        except Exception:
            pass

    def get_asset_list(self):
        raw = self.asset_entry.get().upper()
        return [a.strip() for a in raw.split(",") if a.strip()]

    def toggle_live(self):
        if self.live_switch.get() == 1:
            self.is_live = True
            self._live_lbl.pack(side="right", padx=(8, 0))
            self.check_loop()
        else:
            self.is_live = False
            self._live_lbl.pack_forget()

    def toggle_notifications(self):
        if self.notif_switch.get() == 1:
            self.notifier.enabled = True
            self.update_status("🔔 Notifications: ON")
        else:
            self.notifier.enabled = False
            self.update_status("🔕 Notifications: OFF")

    def save_strategy(self):
        name = self.strat_name_entry.get().strip()
        if not name:
            name = getattr(self, "_last_loaded_strategy", "")
        if not name:
            self.update_status("❌ Enter a name before saving!")
            return
        safe_name = "".join(
            c for c in name if c.isalnum() or c in (" ", "-", "_")).strip()
        if not safe_name:
            self.update_status("❌ Invalid name (use letters/numbers only).")
            return

        path = _STRAT_DIR / f"{safe_name}.json"

        waterfall_data = [
            {
                "active": r["active"].get(), "tf":     r["tf"].get(),
                "ind":    r["ind"].get(),    "params": r["params"].get(),
                "op":     r["op"].get(),     "val":    r["val"].get(),
                "logic":  r["logic"].get(),  "sync":   r["sync"].get(),
                "locked": r["locked"].get(),
                "live":   r["live"].get() if "live" in r else 0,
                "scope":  r["scope"].get() if "scope" in r else "BOTH",
                "source": r["source"].get() if "source" in r else "Close",
                "gate": 0, "gate_tf": "5",
            }
            for r in self.rules_list
        ]
        gate_data = [
            {
                "active":    r["active"].get(),    "tf":     r["tf"].get(),
                "ind":       r["ind"].get(),        "params": r["params"].get(),
                "op":        r["op"].get(),          "val":    r["val"].get(),
                "logic":     r["logic"].get(),       "sync":   0,
                "locked":    0,
                "gate":      1,
                "gate_tf":   r["gate_tf"].get(),
                "direction": r["direction"].get() if "direction" in r else "BOTH",
                "source":    r["source"].get() if "source" in r else "Close",
            }
            for r in self.gate_rules_list
        ]
        _qcfg: QuantConfig = getattr(self, "_quant_cfg", QuantConfig())
        _meta_p0_live    = float(self.meta_p0_slider.get())
        _meta_p_skip_live = float(self.meta_p_skip_entry.get() or "0.0")
        _use_meta_live   = bool(self.meta_gate_var.get())
        meta = {
            "threshold_tf1":    self.threshold_tf1_entry.get(),
            "threshold_tf2":    self.threshold_tf2_entry.get(),
            "trigger_tf1":      self.trigger_tf1_entry.get(),
            "trigger_tf2":      self.trigger_tf2_entry.get(),
            "stf_filter_tf1_op":  self.stf_filter_tf1_op.get(),
            "stf_filter_tf1_val": self.stf_filter_tf1_val.get(),
            "stf_filter_tf2_op":  self.stf_filter_tf2_op.get(),
            "stf_filter_tf2_val": self.stf_filter_tf2_val.get(),
            "entry_mode":       self.entry_mode_menu.get(),
            "chart_tf1":        self.chart_tf1_menu.get(),
            "chart_tf2":        self.chart_tf2_menu.get(),
            "assets":           self.asset_entry.get(),
            "quant": {
                "use_kalman":           _qcfg.use_kalman,
                "kalman_Q":             _qcfg.kalman_Q,
                "kalman_R":             _qcfg.kalman_R,
                "use_garch_threshold":  _qcfg.use_garch_threshold,
                "garch_gamma":          _qcfg.garch_gamma,
                "garch_T_min_factor":   _qcfg.garch_T_min_factor,
                "garch_T_max_factor":   _qcfg.garch_T_max_factor,
                "use_garch_sizing":     _qcfg.use_garch_sizing,
                "garch_m_vol_min":      _qcfg.garch_m_vol_min,
                "garch_m_vol_max":      _qcfg.garch_m_vol_max,
                "use_hmm":              bool(self.hmm_gate_var.get()),
                "hmm_tau":              float(self.hmm_tau_slider.get()),
                "use_meta":             _use_meta_live,
                "meta_p0":              _meta_p0_live,
                "meta_p_skip":          _meta_p_skip_live,
            },
            "use_vol_targeting": bool(self.vol_targeting_var.get()),
            "target_vol_pct":    float(self.vol_target_vol_entry.get() or "1.0"),
        }
        bhv_data = [
            {
                "rule_type":   "mtf_behavior",
                "active":      r["active"].get(),
                "tf":          r["tf"].get(),
                "direction":   r["direction"].get(),
                "threshold":   r["threshold"].get(),
                "min_crosses": r["min_crosses"].get(),
                "lookback":    r["lookback"].get(),
                "logic":       r["logic"].get(),
            }
            for r in self.mtf_behavior_rules_list
        ]
        strategy_data = {
            "meta": meta,
            "rules": waterfall_data + gate_data,
            "mtf_behavior": bhv_data,
        }
        path.write_text(json.dumps(strategy_data, indent=2), encoding="utf-8")
        logger.info("Strategy saved: %s", path)
        self.update_status(f"✅ Saved: {safe_name}")
        self.refresh_strategy_list()

    def load_strategy(self):
        name = self.strategy_var.get()
        path = _STRAT_DIR / f"{name}.json"
        if not name or name in ("Select Strategy", "No saved strats") \
                or not path.exists():
            self.update_status("❌ Select a valid strategy first!")
            return

        if self.rules_list or self.gate_rules_list:
            if not messagebox.askyesno(
                    "Confirm Load",
                    f"Loading '{name}' will replace your current rules.\n"
                    "Any unsaved changes will be lost. Continue?"):
                return

        for rule in self.rules_list:
            rule["frame"].destroy()
        self.rules_list = []

        for rule in self.gate_rules_list:
            rule["frame"].destroy()
        self.gate_rules_list = []

        for rule in self.mtf_behavior_rules_list:
            rule["frame"].destroy()
        self.mtf_behavior_rules_list = []

        raw = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(raw, dict):
            meta  = raw.get("meta", {})
            rules = raw.get("rules", [])

            def _set(entry, default=""):
                return entry if entry else default

            self.threshold_tf1_entry.delete(0, "end")
            self.threshold_tf1_entry.insert(0, _set(meta.get("threshold_tf1"), "40"))
            self.threshold_tf2_entry.delete(0, "end")
            self.threshold_tf2_entry.insert(0, _set(meta.get("threshold_tf2"), "40"))
            self.trigger_tf1_entry.delete(0, "end")
            self.trigger_tf1_entry.insert(0, _set(meta.get("trigger_tf1"),    "20"))
            self.trigger_tf2_entry.delete(0, "end")
            self.trigger_tf2_entry.insert(0, _set(meta.get("trigger_tf2"),    "20"))
            self.stf_filter_tf1_op.set(_set(meta.get("stf_filter_tf1_op"),  ">"))
            self.stf_filter_tf1_val.delete(0, "end")
            self.stf_filter_tf1_val.insert(0, _set(meta.get("stf_filter_tf1_val"), "75"))
            self.stf_filter_tf2_op.set(_set(meta.get("stf_filter_tf2_op"),  ">"))
            self.stf_filter_tf2_val.delete(0, "end")
            self.stf_filter_tf2_val.insert(0, _set(meta.get("stf_filter_tf2_val"), "75"))
            self.entry_mode_menu.set(
                _set(meta.get("entry_mode"), "MTF Sentiment Crossover"))
            if meta.get("chart_tf1"):
                self.chart_tf1_menu.set(meta["chart_tf1"])
            if meta.get("chart_tf2"):
                self.chart_tf2_menu.set(meta["chart_tf2"])
            if meta.get("assets"):
                self.asset_entry.delete(0, "end")
                self.asset_entry.insert(0, meta["assets"])
                self._refresh_sbt_asset_menu()
            _q = meta.get("quant", {})
            _use_meta    = bool(_q.get("use_meta",    False))
            _meta_p0     = float(_q.get("meta_p0",    0.5))
            _meta_p_skip = float(_q.get("meta_p_skip", 0.0))
            self._quant_cfg = QuantConfig(
                use_kalman          = bool(_q.get("use_kalman",          False)),
                kalman_Q            = float(_q.get("kalman_Q",           1e-4)),
                kalman_R            = float(_q.get("kalman_R",           1e-2)),
                use_garch_threshold = bool(_q.get("use_garch_threshold", False)),
                garch_gamma         = float(_q.get("garch_gamma",        1.0)),
                garch_T_min_factor  = float(_q.get("garch_T_min_factor", 0.5)),
                garch_T_max_factor  = float(_q.get("garch_T_max_factor", 2.0)),
                use_garch_sizing    = bool(_q.get("use_garch_sizing",    False)),
                garch_m_vol_min     = float(_q.get("garch_m_vol_min",    0.1)),
                garch_m_vol_max     = float(_q.get("garch_m_vol_max",    2.0)),
                use_hmm             = bool(_q.get("use_hmm",             False)),
                hmm_tau             = float(_q.get("hmm_tau",            0.5)),
                use_meta            = _use_meta,
                meta_p0             = _meta_p0,
                meta_p_skip         = _meta_p_skip,
            )
            # Sync Meta-Labeling UI widgets
            self.meta_gate_var.set(1 if _use_meta else 0)
            self.meta_p0_slider.set(_meta_p0)
            self.meta_p0_lbl.configure(text=f"{_meta_p0:.2f}")
            self.meta_p_skip_entry.delete(0, "end")
            self.meta_p_skip_entry.insert(0, str(_meta_p_skip))
            # Sync HMM regime widgets
            _use_hmm = bool(_q.get("use_hmm", False))
            _hmm_tau = float(_q.get("hmm_tau", 0.5))
            self.hmm_gate_var.set(1 if _use_hmm else 0)
            self.hmm_tau_slider.set(_hmm_tau)
            self.hmm_tau_lbl.configure(text=f"{_hmm_tau:.2f}")
            self.after(0, self._refresh_regime_badge)
            self.vol_targeting_var.set(1 if meta.get("use_vol_targeting", False) else 0)
            self.vol_target_vol_entry.delete(0, "end")
            self.vol_target_vol_entry.insert(0, str(meta.get("target_vol_pct", "1.0")))
        else:
            rules = raw

        wf_count = gate_count = 0
        for item in rules:
            if item.get("gate", 0) == 1:
                self.add_gate_rule_ui(item)
                gate_count += 1
            else:
                self.add_rule_ui(item)
                wf_count += 1

        bhv_count = 0
        if isinstance(raw, dict):
            for item in raw.get("mtf_behavior", []):
                self.add_mtf_behavior_rule_ui(item)
                bhv_count += 1

        logger.info("Strategy loaded: %s (%d wf + %d gate + %d mtf_behavior)",
                    name, wf_count, gate_count, bhv_count)
        self._last_loaded_strategy = name
        self.update_status(
            f"✅ Loaded: {name}  "
            f"({wf_count} waterfall + {gate_count} gate + {bhv_count} MTF behavior rules)")

    # ── Signal History ─────────────────────────────────────────────────────────
    def refresh_history(self):
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        rows = self.signal_logger.get_history(limit=200)
        if not rows:
            return

        for i, (ts, asset, tf, signal, mtf, stf, price, ml_conf) in enumerate(rows):
            ml_text    = f"{ml_conf*100:.0f}%" if ml_conf is not None else "—"
            mtf_text   = f"{mtf:+.1f}%"        if mtf       else "—"
            stf_text   = f"{stf:+.1f}%"        if stf       else "—"
            price_text = f"{price:.4f}"         if price     else "—"

            if "BULL" in str(signal):
                tag = "bull"
            elif "BEAR" in str(signal):
                tag = "bear"
            else:
                tag = "even" if i % 2 == 0 else "odd"

            self.history_tree.insert("", "end",
                values=(str(ts), str(asset), str(tf), str(signal),
                        mtf_text, stf_text, price_text, ml_text),
                tags=(tag,))

    def export_history_csv(self):
        path = str(_STRAT_DIR / "signal_history.csv")
        try:
            out = self.signal_logger.export_csv(path)
            self.update_status(f"✅ History exported to: {out}")
            messagebox.showinfo("Export Complete",
                                f"Signal history saved to:\n{out}")
        except Exception as e:
            self.update_status(f"❌ Export failed: {e}")

    def clear_history(self):
        if messagebox.askyesno("Confirm Clear",
                               "Delete all logged signals permanently?"):
            self.signal_logger.clear()
            self.refresh_history()
            self.update_status("🗑 Signal history cleared.")

    # ── Treeview populate methods ──────────────────────────────────────────────
    def _lt_populate_positions(self, pos_df):
        """Fill the Open Positions treeview (top section of Live Trades tab)."""
        for item in self.lt_pos_tree.get_children():
            self.lt_pos_tree.delete(item)

        if pos_df is None or pos_df.empty:
            self.lt_pos_tree.insert("", "end",
                values=("—", "Δεν υπάρχουν ανοιχτές θέσεις.",
                        "", "", "", "", "", "", "", "", "", "", ""),
                tags=("empty",))
            return

        for i, p in enumerate(pos_df.to_dict("records")):
            gross_pnl = p["unrealized_pnl"]
            gross_pct = p["pnl_pct"]
            net_pnl   = p.get("net_if_closed")     # None if fee unknown
            net_pct   = p.get("net_if_closed_pct")

            # Color by net P&L when available, else by gross
            ref = net_pnl if net_pnl is not None else gross_pnl
            tag = "profit" if ref > 0 else "loss" if ref < 0 else "neutral"

            tp_str  = f"{p['tp_price']:,.4f}" if p.get("tp_price", 0) else "—"
            sl_str  = f"{p['sl_price']:,.4f}" if p.get("sl_price", 0) else "—"
            net_str = f"{net_pnl:+.4f}" if net_pnl is not None else "—"
            npt_str = f"{net_pct:+.2f}%" if net_pct is not None else "—"

            self.lt_pos_tree.insert("", "end",
                values=(
                    i + 1,
                    str(p["symbol"]),
                    p["direction"],
                    f"{p['leverage']}x",
                    f"{p['margin']:,.2f}",
                    f"{p['entry_price']:,.4f}",
                    f"{p['mark_price']:,.4f}",
                    f"{gross_pnl:+.4f}",
                    f"{gross_pct:+.2f}%",
                    net_str,
                    npt_str,
                    tp_str,
                    sl_str,
                ),
                tags=(tag,))

    def _close_lt_position(self):
        """Close the position selected in the Live Trades open-positions tree."""
        sel = self.lt_pos_tree.selection()
        if not sel:
            self.update_status("⚠️ Επιλέξτε θέση πρώτα (κλικ σε γραμμή)")
            return
        vals = self.lt_pos_tree.item(sel[0], "values")
        # columns: ("#", "Asset", "Dir", ...)
        if not vals or len(vals) < 2:
            return
        symbol = str(vals[1]).strip()
        if not symbol:
            return

        engine = getattr(self, "_exec_engine", None)
        if engine is None:
            self.update_status("⚠️ Trading δεν είναι ενεργοποιημένο")
            return

        self.lt_close_pos_btn.configure(state="disabled", text="⏳ Κλείσιμο…")

        def _worker():
            try:
                result = engine.close(symbol, source="manual:lt")
            except Exception as exc:
                logger.error("_close_lt_position %s: %s", symbol, exc)
                result = None
            self.after(0, _done, result)

        def _done(result):
            self.lt_close_pos_btn.configure(
                state="normal", text="🔴 Κλείσε Επιλεγμένη")
            if result is None:
                return
            _push = getattr(self, "push_signal_result", None)
            if _push is not None:
                _push(result)
            self.refresh_live_positions()

        import threading as _th
        _th.Thread(target=_worker, daemon=True).start()

    def _lt_populate(self, trades_df):
        """Fill the closed Trades history table (Treeview)."""
        for item in self.lt_tree.get_children():
            self.lt_tree.delete(item)

        if trades_df is None or trades_df.empty:
            return

        for i, t in enumerate(trades_df.to_dict("records")):
            net   = t["net_pnl"]
            gross = t["gross_pnl"]
            pct   = t["net_pnl_pct"]
            fees  = t["fees_est"]

            close_str = (t["close_time"].strftime("%Y-%m-%d %H:%M")
                         if hasattr(t["close_time"], "strftime")
                         else str(t["close_time"])[:16])

            tag = "profit" if net >= 0 else "loss"
            self.lt_tree.insert("", "end",
                values=(
                    i + 1,
                    close_str,
                    str(t["symbol"]),
                    t["direction"],
                    f"{t['leverage']}x",
                    f"{t['size_usdt']:,.2f}",
                    f"{t['entry_price']:,.4f}",
                    f"{t['exit_price']:,.4f}",
                    f"{gross:+.3f}",
                    f"{-fees:+.3f}",
                    f"{net:+.3f}",
                    f"{pct:+.2f}%",
                ),
                tags=(tag,))

    # ── Tab: Scanner ──────────────────────────────────────────────────────────
    def _build_scanner_tab(self):
        # ── Toolbar ──────────────────────────────────────────────────────────
        toolbar = ctk.CTkFrame(self.tab_scanner, fg_color=_BG2, corner_radius=0)
        toolbar.pack(fill="x", padx=0, pady=0)

        ctk.CTkLabel(toolbar, text="Candles:",
                     font=("Arial", 10), text_color=_T2
                     ).pack(side="left", padx=(12, 4), pady=10)
        self.scanner_candles_var = ctk.StringVar(value="1000")
        ctk.CTkEntry(toolbar, textvariable=self.scanner_candles_var,
                     width=58, **_en()
                     ).pack(side="left", padx=(0, 14))

        self.scanner_run_btn = ctk.CTkButton(
            toolbar, text="▶  Scan All", width=120,
            fg_color=_GRN2, hover_color=_GRN, text_color=_T1, corner_radius=5,
            command=self.run_scanner_threaded)
        self.scanner_run_btn.pack(side="left", padx=(0, 6), pady=10)

        ctk.CTkButton(toolbar, text="Reset States", width=110, **_btn(),
                      command=self._reset_scanner_states
                      ).pack(side="left", pady=10)

        # ── Auto-refresh ──────────────────────────────────────────────────────
        self.scanner_auto_var = ctk.IntVar(value=0)
        self.scanner_auto_btn = ctk.CTkButton(
            toolbar, text="⟳  Auto OFF", width=110,
            fg_color=_BG3, hover_color="#d5d5d5", text_color=_T2,
            corner_radius=5, command=self._scanner_auto_toggle)
        self.scanner_auto_btn.pack(side="left", padx=(10, 0), pady=10)

        self.scanner_status_lbl = ctk.CTkLabel(
            toolbar, text="", font=("Arial", 9), text_color=_T3)
        self.scanner_status_lbl.pack(side="left", padx=(14, 0))

        # ── Watchlist save/load (right side of toolbar) ───────────────────────
        ctk.CTkButton(toolbar, text="📂 Load", width=90, **_btn(),
                      command=self._scanner_load_watchlist
                      ).pack(side="right", padx=(0, 8), pady=10)

        self.scanner_wl_var = ctk.StringVar(value="")
        self.scanner_wl_menu = ctk.CTkOptionMenu(
            toolbar, variable=self.scanner_wl_var,
            values=["—"], width=150, **_om())
        self.scanner_wl_menu.pack(side="right", padx=(0, 4), pady=10)
        self.after(100, self._refresh_scanner_wl_menu)

        ctk.CTkButton(toolbar, text="💾 Save", width=90,
                      fg_color=_GRN2, hover_color=_GRN,
                      text_color=_T1, corner_radius=5,
                      command=self._scanner_save_watchlist
                      ).pack(side="right", padx=(0, 4), pady=10)

        self.scanner_wl_name = ctk.CTkEntry(
            toolbar, placeholder_text="Όνομα watchlist",
            width=140, **_en())
        self.scanner_wl_name.pack(side="right", padx=(0, 4), pady=10)

        ctk.CTkLabel(toolbar, text="Watchlist:",
                     font=("Arial", 10), text_color=_T2
                     ).pack(side="right", padx=(0, 4))

        # ── Column headers ────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self.tab_scanner, fg_color=_BG3, corner_radius=0)
        hdr.pack(fill="x", padx=0, pady=(4, 0))
        for col_text, col_w in [
            ("Asset", 120), ("TF", 55), ("Strategy", 158),
            ("Signal", 178), ("MTF %", 86), ("STF %", 86),
            ("ADX", 70), ("Gate", 70), ("Price", 90), ("24h%", 72),
        ]:
            ctk.CTkLabel(hdr, text=col_text, width=col_w,
                         font=("Arial", 11, "bold"),
                         text_color=_T2).pack(side="left", padx=5, pady=7)

        # ── Scrollable rows ───────────────────────────────────────────────────
        self.scanner_scroll = ctk.CTkScrollableFrame(
            self.tab_scanner, fg_color=_BG2)
        self.scanner_scroll.pack(fill="both", expand=True, padx=0, pady=0)
        self._fix_scroll_region(self.scanner_scroll)

        self._scanner_rows:    dict = {}   # (symbol, tf) → {strategy_var, sig, mtf, stf, adx, gate, frame}
        self._scanner_entries: list = []   # [{"symbol": str, "tf": str}]

        # ── Add-asset footer ──────────────────────────────────────────────────
        footer = ctk.CTkFrame(self.tab_scanner, fg_color=_BG3,
                              corner_radius=0, height=50)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)

        ctk.CTkLabel(footer, text="+ Asset:",
                     font=("Arial", 10), text_color=_T2
                     ).pack(side="left", padx=(12, 5), pady=12)

        self.scanner_add_sym = ctk.CTkEntry(
            footer, placeholder_text="π.χ. AAPL",
            width=140, **_en())
        self.scanner_add_sym.pack(side="left", padx=(0, 8), pady=12)
        self.scanner_add_sym.bind("<Return>", lambda e: self._scanner_add_asset())

        ctk.CTkButton(footer, text="+ Add", width=80, **_btn(),
                      command=self._scanner_add_asset
                      ).pack(side="left", pady=12)

    def _scanner_wl_files(self) -> list:
        files = sorted(
            f.stem[len("scanner_"):] for f in _STRAT_DIR.glob("scanner_*.json")
        )
        return files if files else ["—"]

    def _refresh_scanner_wl_menu(self):
        files = self._scanner_wl_files()
        self.scanner_wl_menu.configure(values=files)
        if self.scanner_wl_var.get() not in files:
            self.scanner_wl_var.set(files[0])

    def _scanner_save_watchlist(self):
        name = self.scanner_wl_name.get().strip()
        if not name:
            name = getattr(self, "_last_loaded_scanner_wl", "")
        if not name:
            self.scanner_status_lbl.configure(text="⚠️  Δώσε όνομα watchlist.")
            return
        assets = []
        for key, row in self._scanner_rows.items():
            sym, tf = key
            strat = row["strategy_var"].get()
            assets.append({"symbol": sym, "tf": tf, "strategy": strat})
        path = _STRAT_DIR / f"scanner_{name}.json"
        path.write_text(json.dumps({"assets": assets}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        self._refresh_scanner_wl_menu()
        self.scanner_wl_var.set(name)
        self.scanner_status_lbl.configure(text=f"✓ Αποθηκεύτηκε: {name}")

    def _scanner_load_watchlist(self):
        name = self.scanner_wl_var.get()
        if not name or name == "—":
            self.scanner_status_lbl.configure(text="⚠️  Επίλεξε watchlist.")
            return
        path = _STRAT_DIR / f"scanner_{name}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.scanner_status_lbl.configure(text=f"⚠️  Σφάλμα φόρτωσης: {exc}")
            return
        # Clear existing rows
        for row in list(self._scanner_rows.values()):
            row["frame"].destroy()
        self._scanner_rows.clear()
        self._scanner_entries.clear()
        # Rebuild
        for e in data.get("assets", []):
            sym   = e.get("symbol", "").upper()
            tf    = e.get("tf", "D")
            strat = e.get("strategy", "—")
            if not sym:
                continue
            key = (sym, tf)
            if key in self._scanner_rows:
                continue
            self._scanner_entries.append({"symbol": sym, "tf": tf})
            self._scanner_build_row(sym, tf, strat)
        self._last_loaded_scanner_wl = name
        self.scanner_status_lbl.configure(
            text=f"✓ Φορτώθηκε: {name}  ({len(self._scanner_entries)} assets)")

    def _scanner_strat_files(self) -> list:
        files = _list_strategies()
        return files if files else ["—"]

    def _refresh_scanner_strat_lists(self):
        files = self._scanner_strat_files()
        for row in self._scanner_rows.values():
            menu = row.get("strat_menu")
            if menu:
                menu.configure(values=files)

    def _scanner_add_asset(self):
        symbol = self.scanner_add_sym.get().strip().upper()
        if not symbol:
            return
        tf    = "D"
        strat = self._scanner_strat_files()[0]
        key   = (symbol, tf)
        if key in self._scanner_rows:
            return
        self._scanner_entries.append({"symbol": symbol, "tf": tf})
        self._scanner_build_row(symbol, tf, strat)
        self.scanner_add_sym.delete(0, "end")

    def _scanner_build_row(self, symbol: str, tf: str, strat: str = "—"):
        current_key = [symbol, tf]   # mutable so on_tf_change can update it
        files = self._scanner_strat_files()
        row   = ctk.CTkFrame(self.scanner_scroll,
                             fg_color=_BG1, corner_radius=6,
                             border_width=1, border_color=_BG3)
        row.pack(fill="x", padx=4, pady=3)

        ctk.CTkLabel(row, text=symbol, width=120,
                     font=("Arial", 12, "bold"),
                     text_color=_T1, anchor="w").pack(side="left", padx=(10, 4), pady=8)

        tf_var = ctk.StringVar(value=tf)

        def on_tf_change(new_tf):
            old_key = tuple(current_key)
            new_key = (symbol, new_tf)
            if new_key in self._scanner_rows:
                tf_var.set(current_key[1])   # revert — duplicate
                return
            row_data = self._scanner_rows.pop(old_key, None)
            if row_data:
                self._scanner_rows[new_key] = row_data
            for e in self._scanner_entries:
                if e["symbol"] == symbol and e["tf"] == old_key[1]:
                    e["tf"] = new_tf
                    break
            self._scanner_states.pop(old_key, None)
            self._scanner_bull_can_fire.pop(old_key, None)
            self._scanner_bear_can_fire.pop(old_key, None)
            current_key[1] = new_tf

        ctk.CTkOptionMenu(row, variable=tf_var, values=_TF_VALUES,
                          width=68, command=on_tf_change, **_om()
                          ).pack(side="left", padx=3)

        strat_var = ctk.StringVar(value=strat if strat in files else files[0])
        strat_menu = ctk.CTkOptionMenu(row, variable=strat_var,
                                       values=files, width=158, **_om())
        strat_menu.pack(side="left", padx=5)

        sig_lbl  = ctk.CTkLabel(row, text="—", width=178,
                                font=("Arial", 12, "bold"),
                                text_color=_T3, anchor="center")
        mtf_lbl  = ctk.CTkLabel(row, text="—", width=86,
                                font=("Arial", 11), text_color=_T3, anchor="center")
        stf_lbl  = ctk.CTkLabel(row, text="—", width=86,
                                font=("Arial", 11), text_color=_T3, anchor="center")
        adx_lbl  = ctk.CTkLabel(row, text="—", width=70,
                                font=("Arial", 11), text_color=_T3, anchor="center")
        gate_lbl  = ctk.CTkLabel(row, text="—", width=70,
                                 font=("Arial", 11), text_color=_T3, anchor="center")
        price_lbl = ctk.CTkLabel(row, text="—", width=90,
                                 font=("Arial", 11), text_color=_T3, anchor="center")
        chg_lbl   = ctk.CTkLabel(row, text="—", width=72,
                                 font=("Arial", 11, "bold"), text_color=_T3, anchor="center")

        sig_lbl  .pack(side="left", padx=5)
        mtf_lbl  .pack(side="left", padx=3)
        stf_lbl  .pack(side="left", padx=3)
        adx_lbl  .pack(side="left", padx=3)
        gate_lbl .pack(side="left", padx=3)
        price_lbl.pack(side="left", padx=3)
        chg_lbl  .pack(side="left", padx=3)

        ctk.CTkButton(
            row, text="×", width=28, height=26, **_btn(),
            command=lambda: self._scanner_remove_asset(tuple(current_key), row)
        ).pack(side="right", padx=8)

        key = (symbol, tf)
        self._scanner_rows[key] = {
            "frame": row, "strategy_var": strat_var, "strat_menu": strat_menu,
            "sig": sig_lbl, "mtf": mtf_lbl, "stf": stf_lbl,
            "adx": adx_lbl, "gate": gate_lbl, "price": price_lbl, "chg": chg_lbl,
        }

    def _scanner_remove_asset(self, key, row_frame):
        row_frame.destroy()
        self._scanner_rows.pop(key, None)
        sym, tf = key
        self._scanner_entries = [
            e for e in self._scanner_entries
            if not (e["symbol"] == sym and e["tf"] == tf)
        ]
        for d in (self._scanner_states, self._scanner_bull_can_fire,
                  self._scanner_bear_can_fire):
            d.pop(key, None)

    def _reset_scanner_states(self):
        self._scanner_states.clear()
        self._scanner_bull_can_fire.clear()
        self._scanner_bear_can_fire.clear()
        for row in self._scanner_rows.values():
            row["sig"]  .configure(text="—", text_color=_T3)
            row["mtf"]  .configure(text="—", text_color=_T3)
            row["stf"]  .configure(text="—", text_color=_T3)
            row["adx"]  .configure(text="—", text_color=_T3)
            row["gate"] .configure(text="—", text_color=_T3)
            row["price"].configure(text="—", text_color=_T3)
            row["chg"]  .configure(text="—", text_color=_T3)
        self.scanner_status_lbl.configure(text="States reset.")

    def _scanner_auto_toggle(self):
        if self.scanner_auto_var.get() == 0:
            self.scanner_auto_var.set(1)
            self.scanner_auto_btn.configure(
                text="⟳  Auto ON", fg_color=_GRN2,
                hover_color=_GRN, text_color=_T1)
            self.run_scanner_threaded()
        else:
            self._scanner_cancel_auto()

    def _scanner_cancel_auto(self):
        self.scanner_auto_var.set(0)
        self.scanner_auto_btn.configure(
            text="⟳  Auto OFF", fg_color=_BG3,
            hover_color="#d5d5d5", text_color=_T2)

    # ── Tab: P&F Chart ────────────────────────────────────────────────────────

    def _build_pnf_tab(self) -> None:
        """
        TradingView-like P&F tab.

        Layout (top → bottom)
        ---------------------
        Toolbar  — Symbol | TF | Indicator | Params | Log | ✏ Draw | ▶ Render | ⚙
        KPI bar  — BOX SIZE | COLUMNS | X COLS | O COLS
        Canvas   — ax1 (P&F scatter) + optional ax2 (indicator), sharex
        Overlay  — semi-transparent loading message placed() over canvas
        """
        # ── 0. Master container (wraps controls + canvas for fullscreen toggling) ─
        # _pnf_tab_holder  — lightweight placeholder that lives inside the tab
        # _pnf_master      — direct child of root so place(in_=self) is valid;
        #                    initially placed over the holder, lifted to root in FS
        self._pnf_tab_holder = ctk.CTkFrame(
            self.tab_pnf, fg_color="transparent", corner_radius=0)
        self._pnf_tab_holder.pack(fill="both", expand=True)

        self._pnf_master = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        self._pnf_master.place(
            in_=self._pnf_tab_holder, relx=0, rely=0, relwidth=1, relheight=1)

        tab = self._pnf_master   # all subsequent widgets use this as parent

        # ── 1. Toolbar ─────────────────────────────────────────────────────────
        tb = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=0)
        tb.pack(fill="x")
        self._pnf_toolbar = tb

        def _tlbl(text):
            ctk.CTkLabel(tb, text=text, font=("Arial", 10),
                         text_color=_T2).pack(side="left", padx=(10, 2), pady=9)

        _tlbl("Symbol:")
        self.pnf_symbol_var = ctk.StringVar(value="BTCUSDT")
        ctk.CTkEntry(tb, textvariable=self.pnf_symbol_var,
                     width=90, **_en()).pack(side="left", padx=(0, 8))

        _tlbl("TF:")
        self.pnf_interval_var = ctk.StringVar(value="60")
        ctk.CTkOptionMenu(tb, variable=self.pnf_interval_var,
                          values=_TF_VALUES, width=68,
                          **_om()).pack(side="left", padx=(0, 8))

        _tlbl("Source:")
        self.pnf_source_var = ctk.StringVar(value="High/Low")
        ctk.CTkOptionMenu(
            tb, variable=self.pnf_source_var,
            values=["High/Low", "Close"], width=88,
            **_om(), command=lambda _: self._pnf_on_visual_change(),
        ).pack(side="left", padx=(0, 8))

        _tlbl("Ind:")
        _PNF_INDS = ["None", "RSI", "StochRSI", "EMA", "MACD", "MACD_Hist", "CCI",
                     "ADX", "DI_plus", "DI_minus", "DI_Diff",
                     "Aroon_Up", "Aroon_Down", "Aroon_Diff", "RSI_SMA", "PSAR"]
        self.pnf_ind_var = ctk.StringVar(value="None")
        ctk.CTkOptionMenu(
            tb, variable=self.pnf_ind_var,
            values=_PNF_INDS, width=112, **_om(),
            command=self._pnf_on_ind_change,
        ).pack(side="left", padx=(0, 4))

        self.pnf_params_var = ctk.StringVar(value="")
        ctk.CTkEntry(tb, textvariable=self.pnf_params_var,
                     placeholder_text="params", width=76, **_en(),
                     ).pack(side="left", padx=(0, 10))

        self._pnf_log_var = ctk.IntVar(value=0)
        ctk.CTkCheckBox(
            tb, text="Log", variable=self._pnf_log_var,
            font=("Arial", 10), text_color=_T2,
            checkmark_color=_T1, fg_color=_BG3,
            hover_color="#d5d5d5", border_color=_BG3, width=20,
            command=self._pnf_on_visual_change,
        ).pack(side="left", padx=(0, 8))


        _tlbl("Tool:")
        self._pnf_tool_var = ctk.StringVar(value="— Off —")
        ctk.CTkOptionMenu(
            tb, variable=self._pnf_tool_var,
            values=["— Off —", "✏ Free Trendline", "⊕ Box-Center Line",
                    "↔ Horizontal Count"],
            width=160, **_om(),
            command=self._pnf_on_tool_change,
        ).pack(side="left", padx=(0, 8))

        self._pnf_run_btn = ctk.CTkButton(
            tb, text="▶  Render", width=108,
            fg_color=_GRN2, hover_color=_GRN, text_color=_T1,
            corner_radius=5, command=self._pnf_run)
        self._pnf_run_btn.pack(side="left", padx=(0, 8), pady=9)

        # ── Saved analyses (per Asset + Timeframe) ───────────────────────────
        self._pnf_save_btn = ctk.CTkButton(
            tb, text="💾 Save", width=72,
            fg_color=_BG3, hover_color=_BG2, text_color=_T1,
            corner_radius=5, command=self._pnf_save_analysis)
        self._pnf_save_btn.pack(side="left", padx=(0, 4), pady=9)

        self._pnf_saved_var = ctk.StringVar(value="(no saved)")
        self._pnf_saved_menu = ctk.CTkOptionMenu(
            tb, variable=self._pnf_saved_var, values=["(no saved)"],
            width=150, **_om(), command=self._pnf_on_saved_selected)
        self._pnf_saved_menu.pack(side="left", padx=(0, 4))

        self._pnf_del_btn = ctk.CTkButton(
            tb, text="🗑", width=34,
            fg_color=_BG3, hover_color=_RED, text_color=_T1,
            corner_radius=5, command=self._pnf_delete_analysis)
        self._pnf_del_btn.pack(side="left", padx=(0, 8), pady=9)

        self._pnf_live_sw = ctk.CTkSwitch(
            tb, text="Live", command=self._pnf_live_toggle,
            button_color=_GRN, button_hover_color=_GRN2,
            progress_color=_GRN2, text_color=_T1,
            font=("Arial", 11, "bold"))
        self._pnf_live_sw.pack(side="left", padx=(0, 12))

        self._pnf_fs_btn = ctk.CTkButton(
            tb, text="⛶  Full Screen", width=118,
            fg_color=_BG3, hover_color=_BG2, text_color=_T2,
            corner_radius=5, command=self._pnf_toggle_fullscreen)
        self._pnf_fs_btn.pack(side="right", padx=(8, 10), pady=9)

        self._pnf_status_lbl = ctk.CTkLabel(
            tb, text="", font=("Arial", 9), text_color=_T3)
        self._pnf_status_lbl.pack(side="left", padx=(4, 0))

        # ── 1b. Settings row (always visible) ──────────────────────────────────
        sr = ctk.CTkFrame(tab, fg_color=_BG3, corner_radius=0)
        sr.pack(fill="x")

        def _slbl(text):
            ctk.CTkLabel(sr, text=text, font=("Arial", 10),
                         text_color=_T2).pack(side="left", padx=(10, 2), pady=7)

        _slbl("Method:")
        self.pnf_method_var = ctk.StringVar(value="atr")
        ctk.CTkOptionMenu(
            sr, variable=self.pnf_method_var,
            values=["atr", "percentage", "traditional"],
            width=118, **_om(),
            command=self._pnf_on_method_change,
        ).pack(side="left", padx=(0, 10))

        self._pnf_boxval_lbl = ctk.CTkLabel(
            sr, text="ATR Period:", font=("Arial", 10), text_color=_T2)
        self._pnf_boxval_lbl.pack(side="left", padx=(0, 2))
        self.pnf_boxval_var = ctk.StringVar(value="14")
        ctk.CTkEntry(sr, textvariable=self.pnf_boxval_var,
                     width=58, **_en()).pack(side="left", padx=(0, 10))

        _slbl("Reversal:")
        self.pnf_reversal_var = ctk.StringVar(value="3")
        ctk.CTkEntry(sr, textvariable=self.pnf_reversal_var,
                     width=36, **_en()).pack(side="left", padx=(0, 10))

        _slbl("Candles:")
        self.pnf_limit_var = ctk.StringVar(value="1000")
        ctk.CTkEntry(sr, textvariable=self.pnf_limit_var,
                     width=58, **_en()).pack(side="left", padx=(0, 10))

        _slbl("Viewport:")
        self.pnf_viewport_var = ctk.StringVar(value="40")
        ctk.CTkEntry(sr, textvariable=self.pnf_viewport_var,
                     width=52, **_en()).pack(side="left", padx=(0, 10))

        # ── 1c. Pattern dropdown button (added to settings row sr) + popup ───
        from pnf_chart import PATTERN_GROUPS as _PNF_PG

        ctk.CTkLabel(sr, text="Patterns:", font=("Arial", 10),
                     text_color=_T2).pack(side="left", padx=(10, 2))
        self._pnf_pat_btn = ctk.CTkButton(
            sr, text="No patterns  ▼", width=168,
            fg_color=_BG3, hover_color="#d5d5d5", text_color=_T2,
            font=("Arial", 10), corner_radius=4,
            command=self._pnf_toggle_pattern_dropdown,
        )
        self._pnf_pat_btn.pack(side="left", padx=(0, 10))

        # Popup frame — hidden until button is clicked; placed over the canvas
        self._pnf_pat_popup = ctk.CTkFrame(
            tab, fg_color=_BG2, corner_radius=6,
            border_width=1, border_color=_BG3)
        self._pnf_pat_popup_visible = False

        _pcb = ctk.CTkFrame(self._pnf_pat_popup, fg_color="transparent")
        _pcb.pack(padx=10, pady=(8, 4))

        self._pnf_pattern_vars = []
        for _idx, _grp in enumerate(_PNF_PG):
            _var = ctk.IntVar(value=0)          # all OFF by default
            self._pnf_pattern_vars.append(_var)
            _short = _grp.split("(")[0].strip().rstrip(" /")
            ctk.CTkCheckBox(
                _pcb, text=_short, variable=_var,
                font=("Arial", 9), text_color=_T2,
                checkmark_color=_T1, fg_color=_BG3,
                hover_color="#d5d5d5", border_color=_BG3, width=20,
                command=self._pnf_pattern_changed,
            ).grid(row=_idx, column=0, sticky="w", padx=(0, 4), pady=2)

        def _pat_all():
            for _v in self._pnf_pattern_vars: _v.set(1)
            self._pnf_pattern_changed()

        def _pat_none():
            for _v in self._pnf_pattern_vars: _v.set(0)
            self._pnf_pattern_changed()

        _pqf = ctk.CTkFrame(self._pnf_pat_popup, fg_color="transparent")
        _pqf.pack(padx=10, pady=(0, 8))
        ctk.CTkButton(_pqf, text="✓ All", width=60,
                      fg_color=_BG3, hover_color="#d5d5d5", text_color=_T2,
                      font=("Arial", 9), corner_radius=4,
                      command=_pat_all).pack(side="left", padx=(0, 4))
        ctk.CTkButton(_pqf, text="✗ None", width=60,
                      fg_color=_BG3, hover_color="#d5d5d5", text_color=_T2,
                      font=("Arial", 9), corner_radius=4,
                      command=_pat_none).pack(side="left")

        # ── 2. Matplotlib canvas ────────────────────────────────────────────
        self.fig_pnf = plt.figure(figsize=(12, 8))
        self.fig_pnf.patch.set_facecolor("white")
        self.ax_pnf  = self.fig_pnf.add_subplot(1, 1, 1)
        self.ax_pnf2 = None
        self.fig_pnf.subplots_adjust(left=0.01, right=0.97, top=0.95, bottom=0.03)
        self._pnf_style_ax1(self.ax_pnf)
        self.ax_pnf.text(
            0.5, 0.5,
            "Configure symbol & timeframe, then press  ▶  Render",
            ha="center", va="center", transform=self.ax_pnf.transAxes,
            color="#cccccc", fontsize=11)

        self.canvas_pnf = FigureCanvasTkAgg(self.fig_pnf, master=tab)
        self.canvas_pnf.get_tk_widget().pack(fill="both", expand=True)
        self._setup_debounced_resize(self.canvas_pnf)
        self.canvas_pnf.draw()

        # ── 4. Loading overlay (created last → renders on top) ──────────────
        self._pnf_overlay = ctk.CTkFrame(
            tab, fg_color=_BG1, corner_radius=10,
            border_width=1, border_color=_BG3)
        self._pnf_overlay_lbl = ctk.CTkLabel(
            self._pnf_overlay, text="", font=("Arial", 12), text_color=_T2)
        self._pnf_overlay_lbl.pack(pady=16, padx=28)

        # ── 5. Interaction controller ───────────────────────────────────────
        self._pnf_split = 0.72   # fraction of chart height given to ax1
        self._pnf_ctrl  = _PnFController(
            self.canvas_pnf,
            get_ax1         = lambda: self.ax_pnf,
            get_ax2         = lambda: self.ax_pnf2,
            on_split_change = self._pnf_on_split_change,
            on_tool_reset   = self._pnf_reset_tool,
        )

        # ── 6. Runtime state ────────────────────────────────────────────────
        self._pnf_fetch_key        = None   # (symbol, interval, limit) of last fetch
        self._pnf_df_cache         = None   # cached raw DataFrame
        self._pnf_pre_fs_geometry  = None   # geometry snapshot before fullscreen
        self._pnf_live_after       = None   # pending after() ID for live poll loop
        self._pnf_live_fetching    = False  # guard: suppress overlapping live fetches
        self._pnf_live_fp          = None   # skip-unchanged fingerprint (reset in _pnf_draw)
        self._pnf_hist_scat_bull   = None   # locked historical X scatter
        self._pnf_hist_scat_bear   = None   # locked historical O scatter
        self._pnf_live_scat_bull   = None   # faded X scatter for active (unconfirmed) column
        self._pnf_live_scat_bear   = None   # faded O scatter for active (unconfirmed) column
        self._pnf_active_col_num   = -1     # active col index — changes on reversal
        self._pnf_last_patterns    : set   = set()  # (col_num, label) baseline for live alerts
        self._pnf_last_alert_cfg   : tuple = ()     # config key — cleared on instrument change
        self._pnf_blit_mgr         = None  # PnFBlitManager — fast live-tick blit path
        # _pnf_pattern_vars, _pnf_pat_btn, _pnf_pat_popup are built
        # during widget creation earlier in this function — do not reset here.
        self._pnf_pat_scat_bull    = None  # triangle-up scatter for bull pattern signals
        self._pnf_pat_scat_bear    = None  # triangle-down scatter for bear pattern signals
        self._pnf_rev_line         = None  # reversal-price line on the active column
        self._pnf_rev_label        = None  # reversal-price text label
        self._pnf_nextbox_line     = None  # next-box price line on the active column
        self._pnf_nextbox_label    = None  # next-box price text label
        self._pnf_timestamps       = []    # epoch-ms per column (col↔time anchoring)
        self._pnf_pending_restore  = None  # saved-analysis payload awaiting a render
        self._pnf_saved_map        = {}    # dropdown label → timeframe (saved list)
        self._pnf_draw_cache       = {}    # (sym,tf) → {trendlines, h_counts} time-anchored
        self._pnf_draw_ctx         = None  # (sym,tf) the controller's drawings belong to
        self.bind("<F11>", lambda _e: self._pnf_toggle_fullscreen())

        # Refresh the saved-analyses dropdown whenever the Symbol changes, and
        # populate it once now for the default symbol.
        self.pnf_symbol_var.trace_add(
            "write", lambda *_a: self._pnf_refresh_saved_list())
        self._pnf_refresh_saved_list()

    def _pnf_toggle_fullscreen(self) -> None:
        top = self.winfo_toplevel()
        fs = not top.attributes("-fullscreen")
        if fs:
            self._pnf_pre_fs_geometry = top.geometry()
            self._pnf_master.place(in_=self, relx=0, rely=0, relwidth=1, relheight=1)
            self._pnf_master.tkraise()
            top.attributes("-fullscreen", True)
        else:
            top.attributes("-fullscreen", False)
            if self._pnf_pre_fs_geometry:
                top.geometry(self._pnf_pre_fs_geometry)
            self._pnf_master.place(
                in_=self._pnf_tab_holder, relx=0, rely=0, relwidth=1, relheight=1)
        self._pnf_fs_btn.configure(
            text="✕  Exit Full Screen" if fs else "⛶  Full Screen")
        self.canvas_pnf.draw_idle()

    def _pnf_on_method_change(self, method: str) -> None:
        labels   = {"atr": "ATR Period:", "percentage": "% of LTP:",
                    "traditional": "Fixed Value:"}
        defaults = {"atr": "14",          "percentage": "0.5",
                    "traditional": "100"}
        self._pnf_boxval_lbl.configure(text=labels.get(method, "Value:"))
        self.pnf_boxval_var.set(defaults.get(method, "14"))

    def _pnf_on_ind_change(self, name: str) -> None:
        """Auto-fill Params from the defaults dict when indicator changes."""
        self.pnf_params_var.set(_IND_DEFAULT_PARAMS.get(name, ""))

    def _pnf_on_visual_change(self) -> None:
        """Re-render from cache when log scale or other visual param changes."""
        if self._pnf_df_cache is not None:
            self._pnf_rerender()

    def _pnf_toggle_pattern_dropdown(self) -> None:
        """Show or hide the pattern selector popup below the Patterns button."""
        if self._pnf_pat_popup_visible:
            self._pnf_pat_popup.place_forget()
            self._pnf_pat_popup_visible = False
            return
        btn    = self._pnf_pat_btn
        master = self._pnf_master
        x = btn.winfo_rootx() - master.winfo_rootx()
        y = btn.winfo_rooty() - master.winfo_rooty() + btn.winfo_height() + 2
        self._pnf_pat_popup.place(x=x, y=y)
        self._pnf_pat_popup.lift()
        self._pnf_pat_popup_visible = True

    def _pnf_pattern_changed(self) -> None:
        """Update the dropdown button label and re-render when a pattern checkbox changes."""
        n     = sum(v.get() for v in self._pnf_pattern_vars)
        total = len(self._pnf_pattern_vars)
        if n == 0:
            label = "No patterns  ▼"
        elif n == total:
            label = "All patterns  ▼"
        else:
            label = f"{n} of {total} patterns  ▼"
        if self._pnf_pat_btn is not None:
            self._pnf_pat_btn.configure(text=label)
        self._pnf_on_visual_change()

    def _pnf_on_split_change(self, ratio: float, final: bool) -> None:
        """Called by _PnFController when the user drags the panel divider."""
        self._pnf_split = max(0.20, min(0.80, ratio))
        if final:
            self._pnf_on_visual_change()
        else:
            self._pnf_reposition_axes()

    # ── Saved analyses (per Asset + Timeframe) ─────────────────────────────────

    @staticmethod
    def _pnf_ts_ms(t) -> "int | None":
        """Convert a pandas Timestamp / datetime to epoch milliseconds."""
        try:
            import pandas as _pd
            return int(_pd.Timestamp(t).value // 1_000_000)
        except Exception:
            return None

    def _pnf_col_to_time(self, x: float) -> float:
        """Map a (possibly fractional) column index → epoch-ms via interpolation.

        Falls back to the raw column value when no per-column timestamps are
        available (degrades to column-index anchoring).
        """
        ts = self._pnf_timestamps
        n = len(ts)
        if n == 0:
            return float(x)
        if n == 1:
            return float(ts[0])
        if x <= 0:
            step = ts[1] - ts[0]
            return float(ts[0] + x * step)               # extrapolate left
        if x >= n - 1:
            step = ts[-1] - ts[-2]
            return float(ts[-1] + (x - (n - 1)) * step)  # extrapolate right
        i = int(x)
        frac = x - i
        return float(ts[i] + frac * (ts[i + 1] - ts[i]))

    def _pnf_time_to_col(self, t: float) -> float:
        """Inverse of _pnf_col_to_time: epoch-ms → fractional column index."""
        ts = self._pnf_timestamps
        n = len(ts)
        if n == 0:
            return float(t)
        if n == 1:
            return 0.0
        if t <= ts[0]:
            step = ts[1] - ts[0]
            return float((t - ts[0]) / step) if step else 0.0   # may be negative
        if t >= ts[-1]:
            step = ts[-1] - ts[-2]
            return float((n - 1) + (t - ts[-1]) / step) if step else float(n - 1)
        import bisect
        j = bisect.bisect_right(ts, t)
        i = j - 1
        span = ts[i + 1] - ts[i]
        frac = (t - ts[i]) / span if span else 0.0
        return float(i + frac)

    def _pnf_refresh_saved_list(self) -> None:
        """Repopulate the 'Saved' dropdown with the current symbol's timeframes."""
        if not hasattr(self, "_pnf_saved_menu"):
            return
        import pnf_store
        sym = (self.pnf_symbol_var.get() or "").strip().upper()
        items = pnf_store.list_timeframes(sym)
        self._pnf_saved_map = {}
        values = ["Saved ▼"]
        for tf, saved_at in items:
            disp = f"{tf}   ·   {saved_at}" if saved_at else str(tf)
            self._pnf_saved_map[disp] = tf
            values.append(disp)
        if len(values) == 1:
            values = ["(no saved)"]
        self._pnf_saved_menu.configure(values=values)
        self._pnf_saved_var.set(values[0])

    def _pnf_on_saved_selected(self, choice: str) -> None:
        """Load the analysis the user picked from the 'Saved' dropdown."""
        tf = self._pnf_saved_map.get(choice)
        # Reset the label back to the placeholder regardless.
        self._pnf_saved_var.set("Saved ▼" if self._pnf_saved_map else "(no saved)")
        if tf is not None:
            self._pnf_load_analysis(tf)

    def _pnf_save_analysis(self) -> None:
        """Save the current chart state for (symbol, timeframe)."""
        import pnf_store
        from datetime import datetime as _dt

        sym = (self.pnf_symbol_var.get() or "").strip().upper()
        tf  = self.pnf_interval_var.get()
        if not sym:
            self._pnf_wcfg(self._pnf_status_lbl,
                           text="No symbol to save.", text_color=_RED)
            return

        ctrl   = self._pnf_ctrl
        anchor = "time" if self._pnf_timestamps else "col"

        trendlines = []
        for e in ctrl._trendlines:
            x0, y0, x1, y1 = e[:4]
            mode = e[4] if len(e) > 4 else "free"
            trendlines.append([self._pnf_col_to_time(x0), y0,
                               self._pnf_col_to_time(x1), y1, mode])

        h_counts = []
        for c in ctrl._h_counts:
            x0, y0, x1, ty = c[:4]
            h_counts.append([self._pnf_col_to_time(x0), y0,
                             self._pnf_col_to_time(x1), ty])

        view = None
        try:
            xl, xr = self.ax_pnf.get_xlim()
            yb, yt = self.ax_pnf.get_ylim()
            view = {"x0": self._pnf_col_to_time(xl), "x1": self._pnf_col_to_time(xr),
                    "y0": float(yb), "y1": float(yt)}
        except Exception:
            pass

        payload = {
            "anchor":     anchor,
            "method":     self.pnf_method_var.get(),
            "boxval":     self.pnf_boxval_var.get(),
            "reversal":   self.pnf_reversal_var.get(),
            "source":     self.pnf_source_var.get(),
            "ind":        self.pnf_ind_var.get(),
            "params":     self.pnf_params_var.get(),
            "limit":      self.pnf_limit_var.get(),
            "viewport":   self.pnf_viewport_var.get(),
            "log":        int(self._pnf_log_var.get()),
            "split":      float(self._pnf_split),
            "patterns":   [int(v.get()) for v in self._pnf_pattern_vars],
            "trendlines": trendlines,
            "h_counts":   h_counts,
            "view":       view,
            "saved_at":   _dt.now().strftime("%Y-%m-%d %H:%M"),
        }

        if pnf_store.get_analysis(sym, tf) is not None:
            from tkinter import messagebox
            if not messagebox.askyesno(
                "Overwrite analysis?",
                f"Υπάρχει ήδη αποθηκευμένη ανάλυση για {sym} [{tf}].\n"
                f"Να αντικατασταθεί;"):
                return

        pnf_store.save_analysis(sym, tf, payload)
        self._pnf_refresh_saved_list()
        self._pnf_wcfg(self._pnf_status_lbl,
                       text=f"💾 Saved {sym} [{tf}]", text_color=_GRN)

    def _pnf_load_analysis(self, tf: str) -> None:
        """Load a saved analysis: apply config, switch TF, re-render, restore drawings."""
        import pnf_store
        sym = (self.pnf_symbol_var.get() or "").strip().upper()
        a = pnf_store.get_analysis(sym, tf)
        if not a:
            self._pnf_wcfg(self._pnf_status_lbl,
                           text=f"No saved analysis for {sym} [{tf}]", text_color=_RED)
            return

        # Turn Live off so the restored static view is not immediately overwritten.
        try:
            if self._pnf_live_sw.get():
                self._pnf_live_sw.deselect()
                self._pnf_live_toggle()
        except Exception:
            pass

        # Apply config. Order matters: method/ind handlers reset boxval/params to
        # their defaults, so call them BEFORE restoring the saved values.
        self.pnf_interval_var.set(str(tf))
        method = a.get("method", "atr")
        self.pnf_method_var.set(method)
        self._pnf_on_method_change(method)
        self.pnf_boxval_var.set(str(a.get("boxval", "14")))
        ind = a.get("ind", "None")
        self.pnf_ind_var.set(ind)
        self._pnf_on_ind_change(ind)
        self.pnf_params_var.set(a.get("params", ""))
        self.pnf_reversal_var.set(str(a.get("reversal", "3")))
        self.pnf_source_var.set(a.get("source", "High/Low"))
        self.pnf_limit_var.set(str(a.get("limit", "1000")))
        self.pnf_viewport_var.set(str(a.get("viewport", "40")))
        self._pnf_log_var.set(int(a.get("log", 0)))
        self._pnf_split = float(a.get("split", self._pnf_split))

        pats = a.get("patterns")
        if pats and len(pats) == len(self._pnf_pattern_vars):
            for v, val in zip(self._pnf_pattern_vars, pats):
                v.set(int(val))
            self._pnf_pattern_changed_label_only()

        # Queue the drawings + view for restoration once the render completes.
        self._pnf_pending_restore = {
            "symbol":     sym,
            "tf":         str(tf),
            "anchor":     a.get("anchor", "time"),
            "trendlines": a.get("trendlines", []),
            "h_counts":   a.get("h_counts", []),
            "view":       a.get("view"),
        }
        self._pnf_run()

    def _pnf_pattern_changed_label_only(self) -> None:
        """Update the Patterns button label without triggering a re-render."""
        n = sum(v.get() for v in self._pnf_pattern_vars)
        total = len(self._pnf_pattern_vars)
        if n == 0:
            label = "No patterns  ▼"
        elif n == total:
            label = "All patterns  ▼"
        else:
            label = f"{n} of {total} patterns  ▼"
        if self._pnf_pat_btn is not None:
            self._pnf_pat_btn.configure(text=label)

    def _pnf_delete_analysis(self) -> None:
        """Delete the saved analysis for the current (symbol, timeframe)."""
        import pnf_store
        from tkinter import messagebox
        sym = (self.pnf_symbol_var.get() or "").strip().upper()
        tf  = self.pnf_interval_var.get()
        if pnf_store.get_analysis(sym, tf) is None:
            self._pnf_wcfg(self._pnf_status_lbl,
                           text=f"Nothing saved for {sym} [{tf}].", text_color=_T3)
            return
        if not messagebox.askyesno(
            "Delete analysis?",
            f"Διαγραφή αποθηκευμένης ανάλυσης για {sym} [{tf}];"):
            return
        pnf_store.delete_analysis(sym, tf)
        self._pnf_refresh_saved_list()
        self._pnf_wcfg(self._pnf_status_lbl,
                       text=f"🗑 Deleted {sym} [{tf}]", text_color=_T3)

    def _pnf_apply_pending_restore(self, ax1) -> None:
        """Apply a queued saved-analysis restore (drawings + view) after a render.

        Converts time-anchored coordinates back to current column indices and
        installs them on the trendline controller. The caller paints them via
        redraw_trendlines() and recaptures the blit background.
        """
        pend = self._pnf_pending_restore
        if not pend:
            return
        ctrl = self._pnf_ctrl
        use_time = (pend.get("anchor", "time") == "time") and bool(self._pnf_timestamps)
        conv = self._pnf_time_to_col if use_time else (lambda v: float(v))

        tl = []
        for e in pend.get("trendlines", []):
            try:
                t0, y0, t1, y1 = e[:4]
                mode = e[4] if len(e) > 4 else "free"
                tl.append((conv(t0), float(y0), conv(t1), float(y1), mode))
            except Exception:
                continue
        ctrl._trendlines = tl

        hc = []
        for c in pend.get("h_counts", []):
            try:
                t0, y0, t1, ty = c[:4]
                hc.append((conv(t0), float(y0), conv(t1), float(ty)))
            except Exception:
                continue
        ctrl._h_counts = hc

        view = pend.get("view")
        if view:
            try:
                ax1.set_xlim(conv(view["x0"]), conv(view["x1"]))
                ax1.set_ylim(float(view["y0"]), float(view["y1"]))
            except Exception:
                pass

        self._pnf_pending_restore = None

    def _pnf_swap_drawings(self, new_sym: str, new_tf: str,
                           restore: bool = True) -> None:
        """Scope drawn trendlines / h-counts to the active (symbol, timeframe).

        Captures the controller's current drawings (column coords → timestamps)
        into an in-session cache under the PREVIOUS context, then — when *restore*
        is True — either queues the new context's cached drawings for restore
        after the render, or clears the controller so the new timeframe starts
        blank. No-op when the context is unchanged (e.g. a box-value re-render on
        the same TF keeps its lines).

        *restore* is False when an explicit Save/Load restore is already queued:
        that payload is authoritative, so we only capture the outgoing context's
        scratch drawings and update the pointer, leaving the queued restore intact.

        In-session only: the cache lives for the app session; the explicit Save
        button remains the path to persist drawings to disk per (symbol, tf).
        """
        new_ctx = (new_sym, str(new_tf))
        if new_ctx == self._pnf_draw_ctx:
            return

        ctrl = self._pnf_ctrl

        # Capture the outgoing context's drawings, anchored to timestamps so they
        # survive the next chart's different column indexing. Uses the still-current
        # _pnf_timestamps (old chart); skipped when unavailable.
        if self._pnf_draw_ctx is not None and self._pnf_timestamps:
            tl = []
            for e in ctrl._trendlines:
                x0, y0, x1, y1 = e[:4]
                mode = e[4] if len(e) > 4 else "free"
                tl.append([self._pnf_col_to_time(x0), y0,
                           self._pnf_col_to_time(x1), y1, mode])
            hc = []
            for c in ctrl._h_counts:
                x0, y0, x1, ty = c[:4]
                hc.append([self._pnf_col_to_time(x0), y0,
                           self._pnf_col_to_time(x1), ty])
            if tl or hc:
                self._pnf_draw_cache[self._pnf_draw_ctx] = {
                    "trendlines": tl, "h_counts": hc}
            else:
                self._pnf_draw_cache.pop(self._pnf_draw_ctx, None)

        # Prepare the incoming context (unless an explicit restore owns it).
        if restore:
            cached = self._pnf_draw_cache.get(new_ctx)
            if cached:
                self._pnf_pending_restore = {
                    "symbol":     new_sym,
                    "tf":         str(new_tf),
                    "anchor":     "time",
                    "trendlines": cached["trendlines"],
                    "h_counts":   cached["h_counts"],
                    "view":       None,
                }
            else:
                ctrl.clear_trendlines()

        self._pnf_draw_ctx = new_ctx

    def _pnf_reposition_axes(self) -> None:
        """Lightweight live resize: reposition ax1/ax2 without fig.clf()."""
        ax1 = self.ax_pnf
        ax2 = self.ax_pnf2
        if ax1 is None or ax2 is None:
            return
        L, R, T, B, hs = 0.01, 0.97, 0.94, 0.04, 0.04
        W   = R - L
        tot = T - B
        sp  = self._pnf_split
        h1  = tot * sp - hs / 2
        h2  = tot * (1.0 - sp) - hs / 2
        ax1.set_position([L, B + tot * (1.0 - sp) + hs / 2, W, h1])
        ax2.set_position([L, B, W, h2])
        self.fig_pnf.canvas.draw_idle()

    def _pnf_on_tool_change(self, choice: str) -> None:
        mode_map = {
            "— Off —":            "off",
            "✏ Free Trendline":   "free",
            "⊕ Box-Center Line":  "snap",
            "↔ Horizontal Count": "hcount",
        }
        self._pnf_ctrl.set_draw_mode(mode_map.get(choice, "off"))

    def _pnf_reset_tool(self) -> None:
        """Double right-click on canvas → deactivate the active drawing tool."""
        self._pnf_tool_var.set("— Off —")
        self._pnf_ctrl.set_draw_mode("off")

    # ── Safe widget helper ────────────────────────────────────────────────────

    @staticmethod
    def _pnf_wcfg(widget, **kwargs) -> None:
        """Configure a CTk/Tk widget, silently ignoring destroyed-widget errors.

        Background threads schedule UI updates via self.after(0, ...).  By the
        time the callback fires the widget may already have been destroyed (tab
        switch, window close, re-init).  Wrapping every configure call here
        prevents the TclError: invalid command name crash.
        """
        try:
            widget.configure(**kwargs)
        except Exception:
            pass

    # ── Run logic (cache-aware) ───────────────────────────────────────────────

    def _pnf_run(self) -> None:
        """
        Two code paths:
          fetch_key unchanged + df cached  → instant re-render, no network call
          otherwise                        → spawn background thread to fetch first
        """
        try:
            limit    = max(100, min(5000, int(self.pnf_limit_var.get() or 500)))
            boxval   = float(self.pnf_boxval_var.get() or 14)
            reversal = max(1, int(self.pnf_reversal_var.get() or 3))
        except ValueError:
            self._pnf_wcfg(self._pnf_status_lbl,
                text="Invalid setting — check Box Value / Reversal / Candles",
                text_color=_RED)
            return

        symbol    = self.pnf_symbol_var.get().strip().upper() or "BTCUSDT"
        interval  = self.pnf_interval_var.get()
        method    = self.pnf_method_var.get()
        source    = self.pnf_source_var.get()
        ind_name  = self.pnf_ind_var.get()
        params    = self.pnf_params_var.get()
        fetch_key = (symbol, interval, limit)   # source intentionally excluded

        # Scope drawn tools to (symbol, timeframe): swap the controller's drawings
        # when the context changes. When an explicit Save/Load restore is already
        # queued it is authoritative, so capture only (restore=False).
        self._pnf_swap_drawings(symbol, interval,
                                restore=self._pnf_pending_restore is None)

        self._pnf_wcfg(self._pnf_run_btn,state="disabled")

        if fetch_key == self._pnf_fetch_key and self._pnf_df_cache is not None:
            self._pnf_wcfg(self._pnf_status_lbl,
                text="Re-rendering on cached data…", text_color=_T3)
            self._pnf_run_engine(
                self._pnf_df_cache, symbol, interval,
                method, boxval, reversal, source, ind_name, params)
        else:
            self._pnf_show_loading(f"Fetching {limit} candles — {symbol} [{interval}]…")
            import threading
            threading.Thread(
                target=self._pnf_worker,
                args=(symbol, interval, limit, method, boxval,
                      reversal, source, ind_name, params, fetch_key),
                daemon=True,
            ).start()

    def _pnf_rerender(self) -> None:
        """Re-run engine + draw from cache. Called by visual-only param changes."""
        try:
            boxval   = float(self.pnf_boxval_var.get() or 14)
            reversal = max(1, int(self.pnf_reversal_var.get() or 3))
        except ValueError:
            return
        symbol   = self.pnf_symbol_var.get().strip().upper() or "BTCUSDT"
        interval = self.pnf_interval_var.get()
        self._pnf_run_engine(
            self._pnf_df_cache, symbol, interval,
            self.pnf_method_var.get(), boxval, reversal,
            self.pnf_source_var.get(),
            self.pnf_ind_var.get(), self.pnf_params_var.get(),
            reset_view=False)

    def _pnf_run_engine(self, df, symbol, interval,
                        method, boxval, reversal, source,
                        ind_name, params, reset_view: bool = True) -> None:
        """Run PnFEngine + draw synchronously on the main thread."""
        from pnf_chart import PnFEngine
        try:
            result = PnFEngine(
                box_method=method, box_value=boxval, reversal=reversal,
                price_source=source,
            ).build(df)
            self._pnf_draw(result, df, symbol, interval,
                           reversal, source, ind_name, params,
                           reset_view=reset_view)
        except Exception as exc:
            self._pnf_wcfg(self._pnf_status_lbl,
                text=f"Engine error: {exc}", text_color=_RED)
            self._pnf_wcfg(self._pnf_run_btn,state="normal", text="▶  Render")

    def _pnf_worker(self, symbol, interval, limit,
                    method, boxval, reversal, source,
                    ind_name, params, fetch_key) -> None:
        """Background thread: fetch OHLCV → cache → engine → schedule draw."""
        try:
            from data_bridge import BybitBridge
            df = BybitBridge().get_prices(
                symbol=symbol, interval=interval, limit=limit)

            if df is None or df.empty:
                def _no_data():
                    self._pnf_hide_loading()
                    self._pnf_wcfg(self._pnf_status_lbl,
                        text=f"No data for {symbol} [{interval}]", text_color=_RED)
                    self._pnf_wcfg(self._pnf_run_btn,state="normal", text="▶  Render")
                self.after(0, _no_data)
                return

            self._pnf_df_cache  = df
            self._pnf_fetch_key = fetch_key

            from pnf_chart import PnFEngine
            result = PnFEngine(
                box_method=method, box_value=boxval, reversal=reversal,
                price_source=source,
            ).build(df)

            def _done():
                self._pnf_hide_loading()
                self._pnf_draw(result, df, symbol, interval,
                               reversal, source, ind_name, params)
                # Provider cap notice: yfinance limits intraday history (1h ≈ 730d),
                # so a stock can return fewer bars than requested. Crypto with a
                # short listing history triggers the same honest warning.
                if len(df) < limit:
                    self._pnf_wcfg(self._pnf_status_lbl,
                        text=(f"⚠️ {len(df)} μπάρες φορτώθηκαν — ζητήθηκαν {limit} "
                              f"(όριο provider για {interval})"),
                        text_color=_T3)
            self.after(0, _done)

        except Exception as exc:
            msg = str(exc)
            def _err():
                self._pnf_hide_loading()
                self._pnf_wcfg(self._pnf_status_lbl,text=f"Error: {msg}", text_color=_RED)
                self._pnf_wcfg(self._pnf_run_btn,state="normal", text="▶  Render")
            self.after(0, _err)

    # ── Live update ───────────────────────────────────────────────────────────

    def _pnf_live_toggle(self) -> None:
        """Called when the Live switch changes state."""
        if self._pnf_live_sw.get() == 1:
            self._pnf_live_tick()          # fire immediately, then every 4 s
        else:
            if self._pnf_live_after is not None:
                self.after_cancel(self._pnf_live_after)
                self._pnf_live_after = None
            self._pnf_wcfg(self._pnf_status_lbl, text="", text_color=_T3)

    def _pnf_live_tick(self) -> None:
        """Recurring poll scheduled via self.after(). Spawns a fetch thread each tick."""
        if self._pnf_live_sw.get() != 1:
            return
        if self._pnf_df_cache is not None and not self._pnf_live_fetching:
            self._pnf_live_fetching = True
            symbol = self.pnf_symbol_var.get().strip().upper() or "BTCUSDT"
            import threading
            threading.Thread(
                target=self._pnf_live_fetch,
                args=(symbol,),
                daemon=True,
            ).start()
        self._pnf_live_after = self.after(4000, self._pnf_live_tick)

    def _pnf_live_fetch(self, symbol: str) -> None:
        """Background thread: get the current ticker price via Bybit, then schedule inject."""
        try:
            from data_bridge import BybitBridge
            session = BybitBridge()._get_session()
            resp = session.get_tickers(category="linear", symbol=symbol)
            if resp.get("retCode") == 0 and resp["result"]["list"]:
                price = float(resp["result"]["list"][0]["lastPrice"])
                self.after(0, lambda p=price: self._pnf_live_inject(p))
        except Exception as exc:
            logger.warning("P&F live fetch error: %s", exc)
        finally:
            self._pnf_live_fetching = False

    # Interval → candle duration in seconds (used by live inject boundary check).
    _PNF_INTERVAL_SECS: dict = {
        "1": 60,      "3": 180,    "5": 300,    "15": 900,
        "30": 1800,   "60": 3600,  "120": 7200, "240": 14400,
        "360": 21600, "720": 43200, "D": 86400, "W": 604800, "M": 2592000,
    }

    def _pnf_live_inject(self, price: float) -> None:
        """Main-thread callback: patch cache, run engine, update active scatter only.

        Candle boundary check: if wall-clock time has advanced past the end of the
        last cached candle, a new fully-initialised row is appended (OHLC = price,
        Volume = 0) rather than corrupting the closed historical candle.
        """
        if self._pnf_df_cache is None or self._pnf_df_cache.empty:
            return
        try:
            import pandas as pd

            interval_sec = self._PNF_INTERVAL_SECS.get(
                self.pnf_interval_var.get(), 3600
            )
            last_row  = self._pnf_df_cache.iloc[-1]
            now       = datetime.now()           # tz-naive Athens local — matches Time column

            # Determine whether a new candle has started
            new_candle = False
            try:
                last_time  = pd.Timestamp(last_row["Time"])
                new_candle = now > last_time + timedelta(seconds=interval_sec)
            except Exception:
                pass   # unparseable Time — fall back to update-in-place

            if new_candle:
                # New candle: append a fully initialised row so the engine sees
                # a clean OHLCV bar.  Open = High = Low = Close = current price.
                try:
                    next_time = pd.Timestamp(last_row["Time"]) + timedelta(seconds=interval_sec)
                except Exception:
                    next_time = pd.Timestamp(now)
                new_row = pd.DataFrame([{
                    "Open":   price, "High": price,
                    "Low":    price, "Close": price,
                    "Volume": 0,    "Time":  next_time,
                }])
                self._pnf_df_cache = pd.concat(
                    [self._pnf_df_cache, new_row], ignore_index=True
                )
            else:
                # Same candle: update Close/High/Low in place
                idx = self._pnf_df_cache.index[-1]
                self._pnf_df_cache.at[idx, "Close"] = price
                self._pnf_df_cache.at[idx, "High"]  = max(float(last_row["High"]),  price)
                self._pnf_df_cache.at[idx, "Low"]   = min(float(last_row["Low"]),   price)

            boxval   = float(self.pnf_boxval_var.get() or 14)
            reversal = max(1, int(self.pnf_reversal_var.get() or 3))
            from pnf_chart import PnFEngine
            method   = self.pnf_method_var.get()
            source   = self.pnf_source_var.get()
            interval = self.pnf_interval_var.get()
            engine = PnFEngine(
                box_method=method, box_value=boxval,
                reversal=reversal, price_source=source,
            )

            # ── Skip-unchanged fast path ──────────────────────────────────────
            # P&F is a box-quantised transform and only the last candle mutates
            # between ticks, so a rebuild is provably identical when the engine
            # config, box_size, row count, and the last candle's snapped footprint
            # are all unchanged. In that case build/alert/blit would be no-ops, so
            # skip them and just refresh the live price text. fp=None forces a
            # rebuild (fail-safe). Footprint is restricted to the engine's consumed
            # input set (box_size already covers Close's ATR effect in HL mode).
            df = self._pnf_df_cache
            try:
                box_size = engine.get_box_size(df)
                last     = df.iloc[-1]
                if source == "Close":
                    foot = (PnFEngine._snap_high(float(last["Close"]), box_size),)
                else:  # "High/Low"
                    foot = (PnFEngine._snap_high(float(last["High"]), box_size),
                            PnFEngine._snap_low (float(last["Low"]),  box_size))
                fp = (method, boxval, reversal, source, interval,
                      box_size, len(df)) + foot
            except Exception:
                fp = None

            if fp is not None and fp == self._pnf_live_fp:
                # Rebuild would be identical → chart already correct.
                self._pnf_wcfg(self._pnf_status_lbl,
                    text=f"● Live  {price:,.4f}", text_color=_RED)
                return

            result = engine.build(df)

            # Capture pre-alert baseline: if the pattern set changes (e.g. a
            # Double Top Breakout appears as the active column extends past a
            # prior high — same column, no reversal), the pattern scatter must
            # be recreated via rerender rather than just blitted in-place.
            _pre_patterns = set(self._pnf_last_patterns)
            self._pnf_alert_new_patterns(result, price)
            _cur_patterns = set(zip(
                result.get("pattern_markers_x", []),
                result.get("pattern_labels", []),
            ))

            if _cur_patterns != _pre_patterns:
                self._pnf_rerender()
            else:
                self._pnf_live_fast_update(result)

            self._pnf_wcfg(self._pnf_status_lbl,
                text=f"● Live  {price:,.4f}", text_color=_RED)
            self._pnf_live_fp = fp
        except Exception as exc:
            logger.warning("P&F live inject error: %s", exc)

    def _pnf_live_fast_update(self, result: dict) -> None:
        """
        Fast live-tick path: update only the faded active-column scatter artists
        via set_offsets() + draw_idle() — no fig.clf(), no axis rebuild.
        Uses incremental _pnf_live_col_update() on column reversal to avoid freeze.
        Falls back to _pnf_rerender() only when scatter artists are missing.
        """
        import numpy as np

        new_acn = result.get("active_col_num", -1)

        # Missing scatter artists → need full initial draw
        if self._pnf_live_scat_bull is None or self._pnf_live_scat_bear is None:
            self._pnf_rerender()
            return

        # Reversal → new column appeared; incremental update instead of full redraw
        if new_acn != self._pnf_active_col_num:
            self._pnf_live_col_update(result)
            return

        abx = result.get("act_bull_x", [])
        aby = result.get("act_bull_y", [])
        aox = result.get("act_bear_x", [])
        aoy = result.get("act_bear_y", [])

        bull_off = np.column_stack([abx, aby]) if abx else np.zeros((0, 2))
        bear_off = np.column_stack([aox, aoy]) if aox else np.zeros((0, 2))

        # Reposition the reversal line/label in place (the active column's extreme
        # may have moved this tick). Drawn by the blit fast-path as a dynamic artist.
        self._pnf_update_reversal_line(result.get("reversal_price"),
                                       result.get("reversal_dir"),
                                       result.get("active_col_num", -1))
        self._pnf_update_nextbox_line(result.get("next_box_price"),
                                      result.get("next_box_dir"),
                                      result.get("active_col_num", -1))

        if self._pnf_blit_mgr is not None:
            # Fast path: restore cached background + overdraw only the active
            # column scatter — zero fig.clf(), zero axis rebuild, zero grid render.
            self._pnf_blit_mgr.blit_live(bull_off, bear_off)
        else:
            self._pnf_live_scat_bull.set_offsets(bull_off)
            self._pnf_live_scat_bear.set_offsets(bear_off)
            self.canvas_pnf.draw_idle()

    def _pnf_live_col_update(self, result: dict) -> None:
        """
        Incremental column update — called when a reversal creates a new P&F column.

        Updates the historical and active scatter offsets in-place (set_offsets)
        then invalidates + recaptures the blit background.  Avoids fig.clf() and
        axis rebuild so even a 1-box reversal on a large chart does not freeze the UI.

        Falls back to _pnf_rerender() when:
          • historical scatter artists do not exist yet (first column after empty open)
          • an indicator subplot is active (ax2 needs x-aligned data update)
          • pattern markers changed (new signals need scatter artist recreation)
        """
        import numpy as np

        # Guard 1: no historical scatter artist to update in place
        if self._pnf_hist_scat_bull is None and len(result.get("hist_bull_x", [])):
            self._pnf_rerender()
            return
        if self._pnf_hist_scat_bear is None and len(result.get("hist_bear_x", [])):
            self._pnf_rerender()
            return

        # Guard 2: indicator subplot active — x-aligned data must be recomputed
        if getattr(self, "ax_pnf2", None) is not None:
            self._pnf_rerender()
            return

        # Guard 3: pattern markers changed — scatter artists need recreation
        new_px = result.get("pattern_markers_x", [])
        new_pl = result.get("pattern_labels", [])
        if set(zip(new_px, new_pl)) != self._pnf_last_patterns:
            self._pnf_rerender()
            return

        # ── Incremental scatter update ────────────────────────────────────────
        hbx = result.get("hist_bull_x", result["bull_x"])
        hby = result.get("hist_bull_y", result["bull_y"])
        hox = result.get("hist_bear_x", result["bear_x"])
        hoy = result.get("hist_bear_y", result["bear_y"])
        abx = result.get("act_bull_x", [])
        aby = result.get("act_bull_y", [])
        aox = result.get("act_bear_x", [])
        aoy = result.get("act_bear_y", [])

        h_bull = np.column_stack([hbx, hby]) if len(hbx) else np.zeros((0, 2))
        h_bear = np.column_stack([hox, hoy]) if len(hox) else np.zeros((0, 2))
        a_bull = np.column_stack([abx, aby]) if len(abx) else np.zeros((0, 2))
        a_bear = np.column_stack([aox, aoy]) if len(aox) else np.zeros((0, 2))

        if self._pnf_hist_scat_bull is not None:
            self._pnf_hist_scat_bull.set_offsets(h_bull)
        if self._pnf_hist_scat_bear is not None:
            self._pnf_hist_scat_bear.set_offsets(h_bear)
        self._pnf_live_scat_bull.set_offsets(a_bull)
        self._pnf_live_scat_bear.set_offsets(a_bear)

        self._pnf_active_col_num = result.get("active_col_num", -1)

        # Move the reversal line/label to the new active column (new direction
        # and price). Recaptured into the background just below.
        self._pnf_update_reversal_line(result.get("reversal_price"),
                                       result.get("reversal_dir"),
                                       self._pnf_active_col_num)
        self._pnf_update_nextbox_line(result.get("next_box_price"),
                                      result.get("next_box_dir"),
                                      self._pnf_active_col_num)

        # Invalidate blit background (historical scatter changed) then recapture.
        # capture_background() does one canvas.draw() to rasterise the updated
        # scatter positions before saving the background buffer.
        if self._pnf_blit_mgr is not None:
            self._pnf_blit_mgr.invalidate()
            try:
                self.canvas_pnf.get_tk_widget().after(
                    0, self._pnf_blit_mgr.capture_background)
            except Exception:
                self.canvas_pnf.draw_idle()
        else:
            self.canvas_pnf.draw_idle()

    def _pnf_alert_new_patterns(self, result: dict, price: float) -> None:
        """Compare result patterns against the stored baseline; log + alert for each new one.

        Called exclusively from _pnf_live_inject so alerts only fire during live
        monitoring — never on full renders or visual-param-only changes.
        """
        p_x   = result.get("pattern_markers_x", [])
        p_y   = result.get("pattern_markers_y", [])
        p_lab = result.get("pattern_labels",    [])

        new_patterns = set(zip(p_x, p_lab))
        fresh = sorted(new_patterns - self._pnf_last_patterns, key=lambda t: (t[0], t[1]))
        self._pnf_last_patterns = new_patterns

        if not fresh:
            return

        symbol   = self.pnf_symbol_var.get().strip().upper() or "BTCUSDT"
        interval = self.pnf_interval_var.get()

        _price_map = {(cx, lb): py for cx, lb, py in zip(p_x, p_lab, p_y)}

        for col_num, label in fresh:
            pat_price = _price_map.get((col_num, label), price)

            # Log to signals.db (non-blocking enqueue)
            try:
                self.signal_logger.log(
                    asset=symbol,
                    tf=interval,
                    signal=f"PnF: {label}",
                    price=pat_price,
                )
            except Exception as _e:
                logger.warning("P&F signal_logger error: %s", _e)

    # ── Reversal line (active column) ──────────────────────────────────────────

    def _pnf_draw_reversal_line(self, ax1, rev_price, rev_dir, acn) -> None:
        """Create the reversal-price line + label on the active (last) column.

        Stores the Line2D / Text handles on self for in-place live updates.
        No-op (handles cleared) when there is nothing valid to draw: no price,
        no active column, or a non-positive price on a log axis.
        """
        self._pnf_rev_line  = None
        self._pnf_rev_label = None
        if rev_price is None or acn is None or acn < 0:
            return
        if self._pnf_log_var.get() and rev_price <= 0:
            return
        color = _RED if rev_dir == "down" else _GRN
        (self._pnf_rev_line,) = ax1.plot(
            [acn - 0.5, acn + 0.5], [rev_price, rev_price],
            color=color, linestyle="--", linewidth=1.6, zorder=6,
            solid_capstyle="butt")
        self._pnf_rev_label = ax1.text(
            acn + 0.55, rev_price, f"{rev_price:.6g}",
            va="center", ha="left", fontsize=9, color=color, fontweight="bold",
            zorder=7,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=0.8))

    def _pnf_update_reversal_line(self, rev_price, rev_dir, acn) -> None:
        """Reposition the existing reversal line/label in place (live ticks).

        Cheap no-op when the artists do not exist or the price is invalid; the
        artists are part of the blit manager's dynamic set, so the caller only
        needs to blit afterwards.
        """
        line, label = self._pnf_rev_line, self._pnf_rev_label
        if (line is None or label is None or rev_price is None
                or acn is None or acn < 0):
            return
        color = _RED if rev_dir == "down" else _GRN
        line.set_data([acn - 0.5, acn + 0.5], [rev_price, rev_price])
        line.set_color(color)
        label.set_position((acn + 0.55, rev_price))
        label.set_text(f"{rev_price:.6g}")
        label.set_color(color)
        _bp = label.get_bbox_patch()
        if _bp is not None:
            _bp.set_edgecolor(color)

    # ── Next-box line (active column) ───────────────────────────────────────────

    def _pnf_draw_nextbox_line(self, ax1, nbx_price, nbx_dir, acn) -> None:
        """Create the next-box price line + label on the active (last) column.

        Marks the level one box_size beyond the current extreme — the price a
        same-direction move must reach to print the next box (column
        continuation). Black dotted, to contrast with the green/red dashed
        reversal line. Stores the handles for in-place live updates; no-op when
        there is nothing valid to draw.
        """
        self._pnf_nextbox_line  = None
        self._pnf_nextbox_label = None
        if nbx_price is None or acn is None or acn < 0:
            return
        if self._pnf_log_var.get() and nbx_price <= 0:
            return
        (self._pnf_nextbox_line,) = ax1.plot(
            [acn - 0.5, acn + 0.5], [nbx_price, nbx_price],
            color="black", linestyle=":", linewidth=1.6, zorder=6,
            solid_capstyle="butt")
        self._pnf_nextbox_label = ax1.text(
            acn + 0.55, nbx_price, f"▸ {nbx_price:.6g}",
            va="center", ha="left", fontsize=9, color="black", fontweight="bold",
            zorder=7,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.8))

    def _pnf_update_nextbox_line(self, nbx_price, nbx_dir, acn) -> None:
        """Reposition the existing next-box line/label in place (live ticks).

        Cheap no-op when the artists do not exist or the price is invalid; the
        artists are part of the blit manager's dynamic set, so the caller only
        needs to blit afterwards.
        """
        line, label = self._pnf_nextbox_line, self._pnf_nextbox_label
        if (line is None or label is None or nbx_price is None
                or acn is None or acn < 0):
            return
        line.set_data([acn - 0.5, acn + 0.5], [nbx_price, nbx_price])
        label.set_position((acn + 0.55, nbx_price))
        label.set_text(f"▸ {nbx_price:.6g}")

    # ── Renderer ──────────────────────────────────────────────────────────────

    def _pnf_draw(self, result: dict, df,
                  symbol: str, interval: str, reversal: int,
                  source: str, ind_name: str, params: str,
                  reset_view: bool = True) -> None:
        """
        Fully re-render the P&F figure.

        1. fig.clf() + re-create ax1 (+ optional ax2 sharex) based on indicator
        2. ax.scatter() X/O markers on ax1
        3. Optional log scale with plain-number formatter
        4. Indicator line on ax2, x-aligned to P&F column indices via col_last_idx
        5. Re-draw persisted trendlines on ax1
        6. Update KPI cards
        """
        import numpy as np
        from matplotlib.ticker import FuncFormatter

        # A full render supersedes any live skip-fingerprint, so the next live
        # tick rebuilds at least once against the freshly drawn chart. Placed in
        # _pnf_draw (not _pnf_run_engine) so it also covers the fetch/reload path
        # (_pnf_worker → _pnf_draw), which bypasses _pnf_run_engine.
        self._pnf_live_fp = None

        # Config change detection (CRITICAL EDGE CASE 3):
        # clear the pattern baseline whenever the user switches symbol, timeframe,
        # or box parameters — otherwise stale (col_num, label) pairs would suppress
        # fresh alerts on a completely different chart configuration.
        _alert_cfg = (
            symbol, interval,
            self.pnf_method_var.get(), self.pnf_boxval_var.get(), reversal,
        )
        if _alert_cfg != self._pnf_last_alert_cfg:
            self._pnf_last_patterns.clear()
            self._pnf_last_alert_cfg = _alert_cfg

        # Capture current xlim before clf() destroys the axes
        _saved_xlim = None
        if not reset_view:
            try:
                _saved_xlim = self.ax_pnf.get_xlim()
            except Exception:
                pass

        fig      = self.fig_pnf
        bull_x   = np.asarray(result["bull_x"],  dtype=float)
        bull_y   = np.asarray(result["bull_y"],  dtype=float)
        bear_x   = np.asarray(result["bear_x"],  dtype=float)
        bear_y   = np.asarray(result["bear_y"],  dtype=float)
        columns  = result["columns"]
        box_size = result["box_size"]
        col_last = result.get("col_last_idx", [])
        rev_price = result.get("reversal_price")
        rev_dir   = result.get("reversal_dir")
        nbx_price = result.get("next_box_price")
        nbx_dir   = result.get("next_box_dir")
        # Per-column timestamps (epoch ms) for save/load coordinate anchoring.
        self._pnf_timestamps = [
            _ms for _ms in (self._pnf_ts_ms(t) for t in result.get("timestamps", []))
            if _ms is not None
        ]
        self._pnf_ctrl.set_box_size(box_size)

        has_data = len(bull_x) + len(bear_x) > 0
        # PSAR is a price overlay on ax1 — it does not need a lower indicator panel
        show_ind = ind_name not in ("None", "", "PSAR") and has_data

        # ── Re-create subplots ───────────────────────────────────────────────
        from matplotlib.gridspec import GridSpec as _GS
        fig.clf()
        fig.patch.set_facecolor("white")
        if show_ind:
            sp = self._pnf_split
            gs = _GS(2, 1, figure=fig,
                     height_ratios=[sp, 1.0 - sp],
                     left=0.01, right=0.97, top=0.94, bottom=0.04, hspace=0.08)
            self.ax_pnf  = fig.add_subplot(gs[0])
            self.ax_pnf2 = fig.add_subplot(gs[1], sharex=self.ax_pnf)
        else:
            self.ax_pnf  = fig.add_subplot(1, 1, 1)
            self.ax_pnf2 = None
            fig.subplots_adjust(left=0.01, right=0.97, top=0.94, bottom=0.03)

        ax1 = self.ax_pnf
        self._pnf_style_ax1(ax1)

        if not has_data:
            ax1.text(0.5, 0.5,
                     "No P&F columns generated.\n"
                     "Try a smaller box size or fetch more candles.",
                     ha="center", va="center", transform=ax1.transAxes,
                     color="#aaaaaa", fontsize=11)
            self.canvas_pnf.draw_idle()
            self._pnf_wcfg(self._pnf_run_btn,state="normal", text="▶  Render")
            self._pnf_wcfg(self._pnf_status_lbl,text="No columns generated.", text_color=_T3)
            return

        all_x  = np.concatenate([bull_x, bear_x])
        all_y  = np.concatenate([bull_y, bear_y])
        n_cols = int(all_x.max()) + 1

        # ── PSAR pre-compute (needed before y-range is locked) ───────────────
        _psar_bull_x, _psar_bull_y = [], []
        _psar_bear_x, _psar_bear_y = [], []
        if ind_name == "PSAR":
            try:
                from indicators import IndicatorFactory as _IF
                _df2 = df.copy()
                _df2, _col = _IF.add_indicators(_df2, "PSAR", params)
                _psar_v = _df2[_col].values.astype(float)
                _closes = _df2["Close"].values.astype(float)
                for _cx, _idx in zip([c["col"] for c in columns], col_last):
                    if 0 <= _idx < len(_psar_v) and np.isfinite(_psar_v[_idx]):
                        _sar = float(_psar_v[_idx])
                        if _sar < float(_closes[_idx]):
                            _psar_bull_x.append(_cx)
                            _psar_bull_y.append(_sar)
                        else:
                            _psar_bear_x.append(_cx)
                            _psar_bear_y.append(_sar)
            except Exception:
                pass

        # Read Viewport limit (used for marker sizing)
        try:
            _viewport = max(10, int(self.pnf_viewport_var.get() or "60"))
        except (ValueError, AttributeError):
            _viewport = 60

        # Marker size based on what will actually be visible — avoids mis-sized markers
        # on first render (xlim_changed callback hasn't fired yet at this point).
        if _saved_xlim is not None:
            visible_cols = max(1.0, _saved_xlim[1] - _saved_xlim[0])
        else:
            visible_cols = float(min(n_cols, _viewport))
        s = max(60, min(500, int(16000 / max(1, visible_cols))))

        # ── Historical locked columns — full opacity ──────────────────────────
        h_bull_x = result.get("hist_bull_x", bull_x)
        h_bull_y = result.get("hist_bull_y", bull_y)
        h_bear_x = result.get("hist_bear_x", bear_x)
        h_bear_y = result.get("hist_bear_y", bear_y)
        if len(h_bull_x):
            self._pnf_hist_scat_bull = ax1.scatter(
                h_bull_x, h_bull_y,
                marker=r"$\mathbf{X}$",
                c=_GRN, s=s, linewidths=0, zorder=4)
        else:
            self._pnf_hist_scat_bull = None
        if len(h_bear_x):
            self._pnf_hist_scat_bear = ax1.scatter(
                h_bear_x, h_bear_y,
                marker=r"$\mathbf{O}$",
                c=_RED, s=s, linewidths=0, zorder=4)
        else:
            self._pnf_hist_scat_bear = None

        # ── Active (unconfirmed) column — faded; updated in-place during live ticks
        a_bull_x = np.asarray(result.get("act_bull_x", []), dtype=float)
        a_bull_y = np.asarray(result.get("act_bull_y", []), dtype=float)
        a_bear_x = np.asarray(result.get("act_bear_x", []), dtype=float)
        a_bear_y = np.asarray(result.get("act_bear_y", []), dtype=float)
        self._pnf_live_scat_bull = ax1.scatter(
            a_bull_x, a_bull_y,
            marker=r"$\mathbf{X}$",
            c=_GRN, s=s, linewidths=0, zorder=4, alpha=0.35)
        self._pnf_live_scat_bear = ax1.scatter(
            a_bear_x, a_bear_y,
            marker=r"$\mathbf{O}$",
            c=_RED, s=s, linewidths=0, zorder=4, alpha=0.35)
        self._pnf_active_col_num = result.get("active_col_num", -1)

        # ── Reversal line — the price the active column must reach to flip ─────
        # Drawn as a short horizontal segment over the active (last) column with
        # the exact price labelled at its right edge. Down-reversal (X col) is
        # red, up-reversal (O col) is green. Skipped on a log axis if ≤ 0.
        self._pnf_draw_reversal_line(ax1, rev_price, rev_dir, self._pnf_active_col_num)

        # ── Next-box line — the price to print one more box (same direction) ──
        # Black dotted segment over the active column, one box_size beyond the
        # current extreme. Contrasts with the green/red dashed reversal line.
        self._pnf_draw_nextbox_line(ax1, nbx_price, nbx_dir, self._pnf_active_col_num)

        # ── Pattern signal markers (▲ bull / ▼ bear) ─────────────────────────
        from pnf_chart import (PATTERN_GROUPS    as _PNF_PG,
                               _PATTERN_GROUP_MAP as _PNF_PGM,
                               COLOR_BULL         as _CB,
                               COLOR_BEAR         as _CR)
        _active_grps = {
            _PNF_PG[j]
            for j, _v in enumerate(self._pnf_pattern_vars)
            if _v.get() == 1
        } if self._pnf_pattern_vars else set(_PNF_PG)

        _p_x   = result.get("pattern_markers_x", [])
        _p_y   = result.get("pattern_markers_y", [])
        _p_lab = result.get("pattern_labels",    [])
        _p_col = result.get("pattern_colors",    [])

        _bull_px: list = []; _bull_py: list = []
        _bear_px: list = []; _bear_py: list = []
        for _x, _y, _lab, _col in zip(_p_x, _p_y, _p_lab, _p_col):
            if _PNF_PGM.get(_lab) not in _active_grps:
                continue
            if _col == _CB:
                _bull_px.append(_x); _bull_py.append(_y)
            else:
                _bear_px.append(_x); _bear_py.append(_y)

        s_pat = max(80, min(600, int(s * 1.4)))
        self._pnf_pat_scat_bull = ax1.scatter(
            _bull_px, _bull_py,
            marker="^", c=_CB, s=s_pat,
            linewidths=0.6, edgecolors="white", zorder=5,
        ) if _bull_px else None
        self._pnf_pat_scat_bear = ax1.scatter(
            _bear_px, _bear_py,
            marker="v", c=_CR, s=s_pat,
            linewidths=0.6, edgecolors="white", zorder=5,
        ) if _bear_px else None

        # ── Log scale ────────────────────────────────────────────────────────
        if self._pnf_log_var.get():
            ax1.set_yscale("log")
            ax1.yaxis.set_major_formatter(FuncFormatter(
                lambda x, _: (
                    "" if x <= 0 else
                    f"{x/1e6:.3g}M" if x >= 1e6 else
                    f"{x:,.0f}"     if x >= 1000 else
                    f"{x:.6g}"
                )
            ))
            # Pin gridlines to the actual P&F box levels so they coincide
            # with markers.  True centering between boxes is impossible with
            # a linear box grid on a log axis; landing ON markers is the best
            # achievable alignment.  FixedLocator filters to visible range
            # automatically on each redraw, so no performance issue.
            from matplotlib.ticker import FixedLocator as _FixedLocator
            _log_ticks = np.unique(all_y).tolist()
            if _log_ticks:
                ax1.yaxis.set_major_locator(_FixedLocator(_log_ticks))

        # ── Axis limits with square-cell initial view ─────────────────────────
        _psar_all_y = _psar_bull_y + _psar_bear_y
        _raw_ymin = min(float(all_y.min()), min(_psar_all_y)) if _psar_all_y else float(all_y.min())
        _raw_ymax = max(float(all_y.max()), max(_psar_all_y)) if _psar_all_y else float(all_y.max())
        # Keep the reversal line inside the visible range (linear scale; on log
        # only when positive) so it is always visible at the right edge.
        if rev_price is not None and (rev_price > 0 or not self._pnf_log_var.get()):
            _raw_ymin = min(_raw_ymin, float(rev_price))
            _raw_ymax = max(_raw_ymax, float(rev_price))
        y_min = _raw_ymin - box_size
        y_max = _raw_ymax + box_size

        _xlim_hi_max = float(n_cols) - 0.5
        _ylim_lo, _ylim_hi = y_min, y_max

        if not reset_view and _saved_xlim is not None:
            # Live tick / visual change — preserve the user's current view
            _xlim_lo = max(-0.5, _saved_xlim[0])
            _xlim_hi = min(_xlim_hi_max, _saved_xlim[1])
        else:
            # Full Render — use the user's Viewport setting; show the most
            # recent _viewport columns aligned to the right edge.
            _n_visible = min(n_cols, _viewport)
            _xlim_hi   = _xlim_hi_max
            _xlim_lo   = float(n_cols - _n_visible) - 0.5

        if not self._pnf_log_var.get():
            from matplotlib.ticker import FuncFormatter as _FF
            # Major ticks: labels at actual box prices (n × box_size from 0)
            ax1.yaxis.set_major_locator(_BoxCenterLocator(box_size))
            ax1.yaxis.set_major_formatter(_FF(lambda x, _: f"{x:.6g}"))
            # Minor ticks: cell-boundary gridlines between markers (no labels)
            ax1.yaxis.set_minor_locator(_BoxGridLocator(box_size))
            ax1.yaxis.grid(False, which="major")
            ax1.yaxis.grid(True,  which="minor",
                           color="#dddddd", linewidth=0.5, linestyle="-")
            ax1.tick_params(axis="y", which="minor", length=0)
        ax1.set_ylim(_ylim_lo, _ylim_hi)
        ax1.set_xlim(_xlim_lo, _xlim_hi)
        ax1.callbacks.connect(
            "xlim_changed",
            lambda _ax: self._pnf_on_xlim_changed(_ax),
        )

        # ── Vertical column grid — full data range so grid survives pan ───────
        ax1.set_xticks(np.arange(-0.5, float(n_cols) + 0.5, 1.0), minor=True)
        ax1.xaxis.grid(True, which="minor",
                       color="#dddddd", linewidth=0.5, linestyle="-")
        ax1.tick_params(axis="x", which="minor", length=0)

        ax1.set_title(
            f"{symbol}  ·  {interval}  ·  P&F  "
            f"[{self.pnf_method_var.get().upper()}  rev:{reversal}  "
            f"box:{box_size:.4g}  src:{source}]",
            color="#333333", fontsize=10, pad=6)

        # ── PSAR overlay on ax1 ───────────────────────────────────────────────
        if ind_name == "PSAR":
            _ps = max(8, min(40, int(1800 / n_cols)))
            _all_psar_x = _psar_bull_x + _psar_bear_x
            _all_psar_y = _psar_bull_y + _psar_bear_y
            if _all_psar_x:
                ax1.scatter(_all_psar_x, _all_psar_y,
                            marker="o", c="#1976d2", s=_ps,
                            linewidths=0, zorder=5)

        # ── Indicator subplot (ax2) ───────────────────────────────────────────
        if show_ind and self.ax_pnf2 is not None:
            ax2 = self.ax_pnf2
            self._pnf_style_ax2(ax2)
            try:
                df2      = df.copy()
                df2, col = self._add_indicators_rs(df2, ind_name, params, "Close", symbol, interval, None)
                ind_vals = df2[col].values.astype(float)

                # Map each P&F column to the indicator value at its last candle
                col_xs = [c["col"] for c in columns]
                col_ys = [
                    float(ind_vals[idx])
                    if (0 <= idx < len(ind_vals)
                        and np.isfinite(ind_vals[idx]))
                    else float("nan")
                    for idx in col_last
                ]
                valid = [(x, y) for x, y in zip(col_xs, col_ys)
                         if np.isfinite(y)]
                if valid:
                    vx, vy = zip(*valid)
                    ax2.plot(vx, vy, color="#1976d2", linewidth=1.2,
                             drawstyle="steps-post")
                    ax2.fill_between(vx, vy, alpha=0.10,
                                     color="#1976d2", step="post")
                ax2.set_ylabel(ind_name, fontsize=8, color="#555555", labelpad=4)
            except Exception as exc:
                ax2.text(0.5, 0.5, f"Indicator error: {exc}",
                         ha="center", va="center",
                         transform=ax2.transAxes,
                         color="#aaaaaa", fontsize=9)

        # ── X-axis timestamps — every 5 columns ──────────────────────────────
        _ts_list = result.get("timestamps", [])
        if _ts_list and len(_ts_list) == len(columns):
            _tidx = list(range(0, len(_ts_list), 5))

            def _fmt_ts(_t, _iv=interval):
                try:
                    if hasattr(_t, "strftime"):
                        return (_t.strftime("%Y-%m-%d") if _iv in ("D", "W", "M")
                                else _t.strftime("%m/%d\n%H:%M"))
                    _s = str(_t)
                    return _s[:16] if len(_s) > 16 else _s
                except Exception:
                    return ""

            _tpos = [columns[i]["col"] for i in _tidx]
            _tlbl = [_fmt_ts(_ts_list[i]) for i in _tidx]
            _lax  = (self.ax_pnf2
                     if show_ind and self.ax_pnf2 is not None
                     else ax1)
            _lax.set_xticks(_tpos)
            _lax.set_xticklabels(_tlbl, rotation=45, ha="right",
                                 fontsize=7, color="#444444")
            _lax.xaxis.grid(False)
            _bot = 0.14 if show_ind else 0.12
            fig.subplots_adjust(bottom=_bot)

        # ── Restore a queued saved analysis (drawings + view), then paint ─────
        # Only on the full render triggered by the matching load.
        _pend = self._pnf_pending_restore
        if (reset_view and _pend
                and _pend.get("symbol") == symbol and _pend.get("tf") == str(interval)):
            self._pnf_apply_pending_restore(ax1)

        # ── Re-paint persisted trendlines ─────────────────────────────────────
        self._pnf_ctrl.redraw_trendlines(ax1)

        # Silently record the full pattern set as the new baseline.
        # Alerts only fire via _pnf_alert_new_patterns (called from _pnf_live_inject),
        # so this ensures the first live tick only alerts on patterns that appear AFTER
        # the user rendered the chart — not on all historical patterns already visible.
        _baseline_x   = result.get("pattern_markers_x", [])
        _baseline_lab = result.get("pattern_labels",    [])
        self._pnf_last_patterns = set(zip(_baseline_x, _baseline_lab))

        # ── Atomic write: pnf_signal.json (P&F → engine.py bridge) ───────────
        # Written after every render so engine.py always has the freshest state.
        # CRITICAL EDGE CASE 4: write to a temp file first, then os.replace() so
        # engine.py never reads a half-written file (atomic on all major platforms).
        try:
            import os as _os
            _pnf_dir_path = PROJECT_ROOT
            _pnf_payload  = {
                "symbol":          symbol,
                "interval":        interval,
                "timestamp":       datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                "direction":       "BULL" if (columns and columns[-1]["type"] == "X") else "BEAR",
                "active_patterns": sorted(set(result.get("pattern_labels", []))),
                "box_size":        box_size,
                "active_col":      result.get("active_col_num", -1),
                "last_price":      float(df["Close"].iloc[-1]) if df is not None and not df.empty else 0.0,
                "valid":           True,
            }
            _tmp = str(_pnf_dir_path / "pnf_signal_temp.json")
            _fin = str(_pnf_dir_path / "pnf_signal.json")
            with open(_tmp, "w", encoding="utf-8") as _f:
                json.dump(_pnf_payload, _f, indent=2)
            _os.replace(_tmp, _fin)
        except Exception as _e:
            logger.warning("P&F JSON bridge write error: %s", _e)

        # draw_idle() updates the screen; capture happens 80 ms later once
        # the Tk geometry pass has settled and the canvas has correct pixel dims.
        self.canvas_pnf.draw_idle()

        # ── Blit manager: (re)create, wire to controller, schedule capture ──────
        from pnf_chart import PnFBlitManager
        if self._pnf_blit_mgr is not None:
            self._pnf_blit_mgr.disconnect()
        self._pnf_blit_mgr = PnFBlitManager(ax1, self.canvas_pnf)
        _dyn = [a for a in (self._pnf_rev_line, self._pnf_rev_label,
                            self._pnf_nextbox_line, self._pnf_nextbox_label)
                if a is not None]
        self._pnf_blit_mgr.setup(self._pnf_live_scat_bull, self._pnf_live_scat_bear,
                                 dynamic_artists=_dyn)
        self._pnf_ctrl.set_blit_manager(self._pnf_blit_mgr)
        self.canvas_pnf.get_tk_widget().after(
            80, self._pnf_blit_mgr.capture_background)

        self._pnf_wcfg(self._pnf_status_lbl,text="", text_color=_T3)
        self._pnf_wcfg(self._pnf_run_btn,state="normal", text="▶  Render")

        # ── Phase 2: schedule square-cell aspect adjustment after canvas settles ─
        # Only on full renders (reset_view=True) and linear scale.
        # Expands ylim to fill the canvas rather than shrinking axes via set_aspect().
        if reset_view and not self._pnf_log_var.get() and n_cols > 0:
            self.canvas_pnf.get_tk_widget().after(
                120, lambda _a=ax1, _b=box_size: self._pnf_adjust_aspect(_a, _b))

    # ── Geometric integrity: expand ylim for square P&F cells ─────────────────

    def _pnf_adjust_aspect(self, ax1: object, box_size: float) -> None:
        """Square P&F cells and size X/O markers to fit exactly one cell each.

        Two responsibilities:
          1. Adjust ylim so 1 data column = 1 box_size in pixel space (square cells).
          2. Set scatter marker sizes from the actual cell pixel width so each X/O
             fills ~85 % of its cell without overflowing into the next.

        Uses get_window_extent() for pixel-accurate measurements. Called after
        full renders AND on every xlim change (zoom/pan) via _pnf_on_xlim_changed.
        """
        import numpy as np
        try:
            bbox = ax1.get_window_extent()
            if bbox.width < 10 or bbox.height < 10:
                return
            xl, xr  = ax1.get_xlim()
            yb, yt  = ax1.get_ylim()
            n_vis        = max(xr - xl, 1e-9)
            px_per_col   = bbox.width / n_vis

            # ── 1. Marker size — pixel-accurate ──────────────────────────────
            # Convert cell width from pixels → typographic points (72 pt = 1 in).
            # s = area in pt².  Text markers ($\mathbf{X}$) render at ~sqrt(s) pt
            # per side, so fill_factor = 0.75 → marker ≈ 87 % of cell width.
            dpi      = self.canvas_pnf.figure.get_dpi()
            cell_pt  = px_per_col * 72.0 / max(dpi, 1.0)
            s        = float(max(20,  min(500, cell_pt ** 2 * 0.75)))
            s_pat    = float(max(30,  min(600, s * 1.4)))
            _needs_draw = False
            for _sc, _sz in (
                (self._pnf_hist_scat_bull,                       s),
                (self._pnf_hist_scat_bear,                       s),
                (getattr(self, '_pnf_live_scat_bull', None),     s),
                (getattr(self, '_pnf_live_scat_bear', None),     s),
                (self._pnf_pat_scat_bull,                        s_pat),
                (self._pnf_pat_scat_bear,                        s_pat),
            ):
                if _sc is not None:
                    _n = len(_sc.get_offsets())
                    if _n:
                        _sc.set_sizes(np.full(_n, _sz))
                        _needs_draw = True

            # ── 2. Square-cell ylim ───────────────────────────────────────────
            needed_range  = bbox.height * box_size / px_per_col
            current_range = yt - yb
            if abs(needed_range - current_range) / max(1e-9, current_range) >= 0.02:
                ymid = (yb + yt) / 2
                ax1.set_ylim(ymid - needed_range / 2, ymid + needed_range / 2)
                _needs_draw = True

            if _needs_draw:
                self.canvas_pnf.draw_idle()
                if self._pnf_blit_mgr is not None:
                    self._pnf_blit_mgr.invalidate()
                    self.canvas_pnf.get_tk_widget().after(
                        80, self._pnf_blit_mgr.capture_background)
        except Exception:
            pass

    # ── Phase 3: adaptive Y-grid density ─────────────────────────────────────

    # Multiplier ladder: pick the smallest step that keeps visible ticks ≤ 40.
    _GRID_STEPS = (1, 2, 5, 10, 25, 50, 100, 250, 500)

    def _pnf_on_ylim_changed(self, ax: object) -> None:
        """Re-affirm locators on zoom/pan so they survive any Matplotlib internal reset."""
        try:
            bs = self._pnf_ctrl._box_size
            if bs <= 0:
                return
            from matplotlib.ticker import FuncFormatter as _FF
            ax.yaxis.set_major_locator(_BoxCenterLocator(bs))
            ax.yaxis.set_major_formatter(_FF(lambda x, _: f"{x:.6g}"))
            ax.yaxis.set_minor_locator(_BoxGridLocator(bs))
            ax.yaxis.grid(False, which="major")
            ax.yaxis.grid(True,  which="minor",
                          color="#dddddd", linewidth=0.5, linestyle="-")
            ax.tick_params(axis="y", which="minor", length=0)
        except Exception:
            pass

    def _pnf_on_xlim_changed(self, ax: object) -> None:
        """Re-square cells and resize markers when a zoom/pan xlim change settles.

        Matplotlib fires xlim_changed many times during a single scroll-zoom or
        click-drag pan. The pixel-accurate aspect recompute + canvas redraw is
        expensive, so it is debounced with a trailing-edge timer: the blit
        background is invalidated immediately (cheap), and the recompute+redraw
        runs once, ~60 ms after the gesture stops. The settled end-state (cell
        squareness, marker sizing) is identical to applying it on every event.
        """
        try:
            if self._pnf_blit_mgr is not None:
                self._pnf_blit_mgr.invalidate()
            _prev = getattr(self, "_pnf_xlim_after_id", None)
            if _prev is not None:
                try:
                    self.after_cancel(_prev)
                except Exception:
                    pass
            self._pnf_xlim_after_id = self.after(
                60, lambda _ax=ax: self._pnf_apply_xlim_aspect(_ax))
        except Exception:
            pass

    def _pnf_apply_xlim_aspect(self, ax: object) -> None:
        """Trailing-edge handler: apply pixel-accurate aspect + redraw once.

        Invoked by the _pnf_on_xlim_changed debounce timer after a zoom/pan
        gesture settles. Carries the same recompute as before — only the call
        frequency changed.
        """
        self._pnf_xlim_after_id = None
        try:
            try:
                _bs = getattr(getattr(self, '_pnf_ctrl', None), '_box_size', 0.0)
                if _bs > 0 and not self._pnf_log_var.get():
                    self._pnf_adjust_aspect(ax, _bs)
            except Exception:
                pass
            self.canvas_pnf.draw_idle()
            # Unconditional recapture: _pnf_adjust_aspect only schedules a
            # capture when _needs_draw=True.  When cells are already square
            # (or on log scale), draw_idle() above still invalidates _bg via
            # the draw_event hook — ensure the blit background is refreshed.
            if self._pnf_blit_mgr is not None:
                try:
                    self.canvas_pnf.get_tk_widget().after(
                        80, self._pnf_blit_mgr.capture_background)
                except Exception:
                    pass
        except Exception:
            pass

    # ── Axis stylers ──────────────────────────────────────────────────────────

    @staticmethod
    def _pnf_style_ax1(ax) -> None:
        ax.set_facecolor("white")
        ax.tick_params(colors="#444444", labelsize=8)
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()
        ax.set_xticks([])
        ax.xaxis.grid(False, which="both")
        ax.yaxis.grid(True, color="#dddddd", linewidth=0.5, linestyle="-")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#dddddd")

    @staticmethod
    def _pnf_style_ax2(ax) -> None:
        ax.set_facecolor("#f9f9f9")
        ax.tick_params(colors="#555555", labelsize=7)
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()
        ax.set_xticks([])
        ax.xaxis.grid(False)
        ax.yaxis.grid(True, color="#eeeeee", linewidth=0.5, linestyle="-")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#dddddd")

    # ── Loading overlay ───────────────────────────────────────────────────────

    def _pnf_show_loading(self, msg: str = "Loading…") -> None:
        ax = self.ax_pnf
        ax.cla()
        self.fig_pnf.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#eeeeee")
        ax.text(0.5, 0.54, "⏳", ha="center", va="center",
                transform=ax.transAxes, fontsize=36, color="#dddddd")
        ax.text(0.5, 0.44, msg, ha="center", va="center",
                transform=ax.transAxes, fontsize=11, color="#aaaaaa")
        self.fig_pnf.tight_layout(pad=0.6)
        self.canvas_pnf.draw()   # synchronous: forces repaint before thread starts

        self._pnf_overlay_lbl.configure(text=f"⏳  {msg}")
        self._pnf_overlay.place(relx=0.5, rely=0.62, anchor="center")
        self._pnf_overlay.lift()

    def _pnf_hide_loading(self) -> None:
        self._pnf_overlay.place_forget()

    def _redraw_pnf_canvas(self) -> None:
        """Re-flush the P&F canvas on tab switch to prevent blank chart."""
        if hasattr(self, "canvas_pnf"):
            try:
                self.canvas_pnf.draw_idle()
            except Exception:
                pass

    # ── Tab: Portfolio Risk Metrics ───────────────────────────────────────────

    def _build_risk_metrics_tab(self) -> None:
        tab = self.tab_risk_metrics

        hdr = ctk.CTkFrame(tab, fg_color=_BG3, corner_radius=0, height=36)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(
            hdr, text="Portfolio Risk Metrics  (R analytics output)",
            font=("Arial", 12, "bold"), text_color=_T1,
        ).pack(side="left", padx=12, pady=8)

        self._risk_scroll = ctk.CTkScrollableFrame(tab, fg_color=_BG2)
        self._risk_scroll.pack(fill="both", expand=True, padx=10, pady=8)
        self._fix_scroll_region(self._risk_scroll)

        self._populate_risk_metrics()

    def _refresh_regime_badge(self) -> None:
        """Read regime_state_{SYMBOL}.json and update the HMM regime badge."""
        assets = [a.strip().upper() for a in self.asset_entry.get().split(",") if a.strip()]
        symbol = assets[0] if assets else ""
        if not symbol:
            self.hmm_regime_badge.configure(text="— (no asset set)", text_color=_T3)
            return
        path = _STRAT_DIR / f"regime_state_{symbol}.json"
        if not path.exists():
            self.hmm_regime_badge.configure(
                text=f"No JSON for {symbol}", text_color=_T3)
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("regime badge: failed to read %s — %s", path, exc)
            self.hmm_regime_badge.configure(text="Read error", text_color=_RED)
            return
        current = data.get("current_regime", {})
        label = current.get("label", "?")
        pbs = current.get("posterior_by_state", {})
        trend_ids = [str(i) for i in data.get("trend_regime_ids", [])]
        if pbs and trend_ids:
            try:
                p_trend = max(
                    (float(pbs.get(s, 0.0)) for s in trend_ids),
                    default=0.0,
                )
            except (TypeError, ValueError):
                raw = current.get("posterior_prob")
                p_trend = float(raw) if raw is not None else 0.0
        else:
            raw = current.get("posterior_prob")
            p_trend = float(raw) if raw is not None else 0.0
        tau = self.hmm_tau_slider.get()
        if not self.hmm_gate_var.get():
            badge_color = _T3
        elif p_trend >= tau:
            badge_color = _GRN
        else:
            badge_color = _RED
        self.hmm_regime_badge.configure(
            text=f"{label}  P_trend={p_trend * 100:.1f}%",
            text_color=badge_color,
        )

    def _populate_risk_metrics(self) -> None:
        """Render (label, value) rows from r_analytics into the risk metrics panel."""
        for w in self._risk_scroll.winfo_children():
            w.destroy()

        metrics: Optional[PortfolioRiskMetrics] = getattr(self, "_r_analytics", None)

        if metrics is None:
            ctk.CTkLabel(
                self._risk_scroll,
                text="No analytics data — run R pipeline first",
                font=("Arial", 12), text_color=_T3,
            ).pack(pady=40)
            return

        if metrics.symbol or metrics.generated_at:
            ctk.CTkLabel(
                self._risk_scroll,
                text=f"{metrics.symbol or ''}  ·  Generated: {metrics.generated_at or '—'}",
                font=("Arial", 10), text_color=_T3,
            ).pack(anchor="w", padx=4, pady=(6, 4))

        for i, (label, value) in enumerate(metrics.display_rows()):
            row_bg = _BG1 if i % 2 == 0 else _BG2
            row = ctk.CTkFrame(self._risk_scroll, fg_color=row_bg, corner_radius=4)
            row.pack(fill="x", padx=2, pady=1)
            ctk.CTkLabel(
                row, text=label, width=200,
                font=("Arial", 11), text_color=_T2, anchor="w",
            ).pack(side="left", padx=(12, 4), pady=6)
            ctk.CTkLabel(
                row, text=value, width=120,
                font=("Arial", 11, "bold"), text_color=_T1, anchor="e",
            ).pack(side="left", padx=(4, 12), pady=6)
