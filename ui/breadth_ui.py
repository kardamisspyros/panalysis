"""
breadth_ui.py
=============
Market-Breadth analysis window — NYSE breadth indicators displayed in a
standalone CTkToplevel window opened from the application menu bar.

Public surface
--------------
    open_breadth_window(parent)  ← called by the menu entry
    BreadthWindow                ← CTkToplevel subclass
    BreadthPanel                 ← CTkFrame subclass (all logic lives here)

State is persisted in breadth_state.json (same directory as this file)
so the user's last-used start-date and indicator survive app restarts.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Optional

import customtkinter as ctk
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from breadth_analyzer import (
    INDEX_NAMES,
    calc_mcclellan,
    calc_nhnl,
    calc_relative_strength,
    calc_sector_rs_scan,
    fetch_nyse_breadth,
    get_index_proxy,
    get_index_universe,
    get_latest_snapshot,
)

logger = logging.getLogger("QuantBot.BreadthUI")

from app_paths import PROJECT_ROOT, STRATEGIES_DIR
_STATE_PATH:        Path = PROJECT_ROOT / "breadth_state.json"
_SECTOR_ETF_PATH:   Path = PROJECT_ROOT / "sector_etf_map.json"
_SRS_PRESETS_PATH:  Path = PROJECT_ROOT / "srs_presets.json"
_STRAT_DIR: Path = STRATEGIES_DIR

# Mirror ui_builder._list_strategies: hide system/non-strategy JSON files.
_SYS_PREFIXES = ("ml_", "tpsl_", "signal_history", "scanner_", "breadth_", "pnf_")

# Evaluation timeframes offered for the index scan (Bybit-style intervals).
_SCAN_TIMEFRAMES = ["D", "240", "60", "15"]


def _list_strategy_names() -> list[str]:
    """Return saved strategy stems, excluding system/non-strategy JSON files."""
    return sorted(
        f.stem for f in _STRAT_DIR.glob("*.json")
        if not any(f.stem.startswith(p) for p in _SYS_PREFIXES)
    )


_INDICATORS = [
    "A/D Line",
    "McClellan Osc",
    "Summation Index",
    "NH/NL Index",
    "Relative Strength",
    "Sector RS Scan",
    "Strategy Breadth",
]


def _load_sector_etf_defaults() -> tuple[list[str], dict[str, str]]:
    """Return (etf_list, etf_to_sector) from sector_etf_map.json.

    etf_list     : ordered list of ETF tickers (values in the JSON, no _fallback)
    etf_to_sector: reverse map  ETF → sector name
    """
    try:
        raw: dict = json.loads(_SECTOR_ETF_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {}
    etf_to_sector: dict[str, str] = {}
    order: list[str] = []
    for sector, etf in raw.items():
        if sector.startswith("_"):
            continue
        ticker = str(etf).upper()
        etf_to_sector[ticker] = sector
        if ticker not in order:
            order.append(ticker)
    return order, etf_to_sector

def _merge_srs_results(res_tf1: list, res_tf2: list) -> list:
    """Merge two per-TF scan results into a unified list sorted by signal strength.

    Each output row: {ticker, sector, tf1: dict|None, tf2: dict|None}

    Sort order:
        0  Bull + Bull  (sorted by tf1 streak desc)
        1  Bull + only-tf1
        2  Bull + Bear
        3  Bear + Bull
        4  Bear + only-tf1
        5  Bear + Bear  (sorted by tf1 streak desc)
    """
    by_ticker: dict = {}
    for r in res_tf1:
        t = r["ticker"]
        by_ticker[t] = {"ticker": t, "sector": r["sector"], "tf1": r, "tf2": None}
    for r in res_tf2:
        t = r["ticker"]
        if t in by_ticker:
            by_ticker[t]["tf2"] = r
        else:
            by_ticker[t] = {"ticker": t, "sector": r["sector"],
                            "tf1": None, "tf2": r}

    def _key(row: dict) -> tuple:
        d1 = row["tf1"]
        d2 = row["tf2"]
        a1 = d1["above"] if d1 else None
        a2 = d2["above"] if d2 else None
        s1 = d1["streak"] if d1 else 0
        s2 = d2["streak"] if d2 else 0
        if   a1 is True  and a2 is True:  pri = 0
        elif a1 is True  and a2 is None:  pri = 1
        elif a1 is True  and a2 is False: pri = 2
        elif a1 is False and a2 is True:  pri = 3
        elif a1 is None  and a2 is True:  pri = 4
        elif a1 is False and a2 is None:  pri = 5
        else:                              pri = 6   # Bear + Bear or None + Bear
        return (pri, -s1, -s2)

    return sorted(by_ticker.values(), key=_key)


_DARK_BG   = "#1c1c1e"
_DARK_AX   = "#2c2c2e"
_DARK_TEXT = "#e5e5ea"
_DARK_GRID = "#3a3a3c"
_ACCENT_G  = "#30d158"
_ACCENT_R  = "#ff453a"
_ACCENT_B  = "#0a84ff"
_ACCENT_Y  = "#ffd60a"

# Module-level singleton reference so only one window can exist at a time.
_active_window: Optional["BreadthWindow"] = None


# ── Public entry point ─────────────────────────────────────────────────────────

def open_breadth_window(parent: ctk.CTk) -> None:
    """
    Open BreadthWindow as a CTkToplevel attached to *parent*.

    If a window is already open, brings it to the foreground instead
    of creating a second instance (singleton pattern).
    """
    global _active_window

    if _active_window is not None:
        try:
            _active_window.lift()
            _active_window.focus_force()
            return
        except Exception:
            _active_window = None

    _active_window = BreadthWindow(parent)


# ── Window ─────────────────────────────────────────────────────────────────────

class BreadthWindow(ctk.CTkToplevel):
    """Standalone toplevel window hosting a single BreadthPanel."""

    def __init__(self, parent: ctk.CTk) -> None:
        super().__init__(parent)
        self.title("Market Breadth")
        self.geometry("1100x700")
        self.resizable(True, True)
        self.minsize(800, 560)

        # The parent IS the main application (QuantBotApp); the Strategy-Breadth
        # scan delegates to its engine service layer (run_index_strategy_breadth).
        self._app = parent

        self._panel = BreadthPanel(self, on_close=self._on_close, app=parent)
        self._panel.pack(fill="both", expand=True)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Bring the window in front of the main app on open. CTkToplevel can
        # otherwise appear behind the parent on Windows; a brief topmost toggle
        # forces it forward without permanently pinning it above other windows.
        self.after(10, self._bring_to_front)

    def _bring_to_front(self) -> None:
        """Maximise, lift above the main app, then drop the topmost flag."""
        try:
            # Maximise on Windows; fall back to a large geometry elsewhere.
            try:
                self.state("zoomed")
            except Exception:
                self.geometry("1600x900")
            self.lift()
            self.focus_force()
            self.attributes("-topmost", True)
            self.after(300, lambda: self.attributes("-topmost", False))
        except Exception as exc:
            logger.debug("BreadthWindow bring-to-front skipped: %s", exc)

    def _on_close(self) -> None:
        """Persist state then destroy this window and clear the singleton."""
        global _active_window
        # Signal any in-flight index scan to stop queuing more work.
        self._panel._scan_cancelled = True
        try:
            self._panel.save_state()
        except Exception as exc:
            logger.warning("Could not save breadth state: %s", exc)
        _active_window = None
        self.destroy()


# ── Panel ──────────────────────────────────────────────────────────────────────

class BreadthPanel(ctk.CTkFrame):
    """
    Main content frame for the Market Breadth window.

    Layout
    ------
    Left (220 px)  — controls: date, indicator selector, RS pair, load button.
    Right (expand) — matplotlib chart (top 80 %) + dashboard strip (bottom 20 %).
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(self, parent: ctk.CTkToplevel, on_close: callable,
                 app: Optional[object] = None) -> None:
        super().__init__(parent, fg_color="#f0f0f0", corner_radius=0)
        self._on_close_cb = on_close
        self._app = app                             # main app (engine service layer)

        # Per-kind result cache: each function ("breadth" | "rs" | "srs" |
        # "strategy") keeps its own last load, so switching the indicator
        # re-renders instantly without a reload. value = {df, snapshot[, index]}.
        self._cache: dict[str, dict] = {}
        self._breadth_index: str   = "S&P 500"      # universe of the last breadth load
        self._canvas: Optional[FigureCanvasTkAgg] = None
        self._figure: Optional[Figure]            = None
        self._sb_container:  Optional[ctk.CTkFrame] = None  # Strategy-Breadth split layout
        self._srs_container: Optional[ctk.CTkFrame] = None  # Sector RS Scan table
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._scan_cancelled: bool = False

        # Sector RS Scan — ETF list
        _default_etfs, self._srs_etf_to_sector = _load_sector_etf_defaults()

        state = self._load_state()
        self._start_date_default: str = state.get("start_date", "2015-01-01")
        self._indicator_default: str  = state.get("indicator",  "McClellan Osc")
        self._strat_default: str      = state.get("sb_strategy", "Stocks SMA")
        self._index_default: str      = state.get("sb_index",    INDEX_NAMES[0])
        self._tf_default: str         = state.get("sb_tf",       _SCAN_TIMEFRAMES[0])

        # SRS state: custom tickers added by user + unchecked tickers + TF defaults
        self._srs_custom_etfs: list[str] = state.get("srs_custom_etfs", [])
        srs_unchecked: list[str]         = state.get("srs_unchecked", [])
        self._srs_tf1_default: str        = state.get("srs_tf1",    "1wk")
        self._srs_tf2_default: str        = state.get("srs_tf2",    "1d")
        self._srs_start1_default: str     = state.get("srs_start1", "2010-01-01")
        self._srs_start2_default: str     = state.get("srs_start2", "2020-01-01")
        self._srs_ma1_default: int        = state.get("srs_ma1",    42)
        self._srs_ma2_default: int        = state.get("srs_ma2",    42)
        self._srs_all_etfs: list[str]    = _default_etfs + [
            t for t in self._srs_custom_etfs if t not in _default_etfs
        ]
        # BooleanVar dict built after widgets are created; pre-compute set here
        self._srs_unchecked_set: set[str] = set(srs_unchecked)
        self._srs_etf_vars: dict[str, ctk.BooleanVar] = {}

        self._build_left_panel()
        self._build_right_panel()
        self._build_dashboard()

        # Hide RS frame initially if needed
        self._on_indicator_change(self._indicator_var.get())

    # ── State persistence ──────────────────────────────────────────────────────

    def _load_state(self) -> dict:
        """Return saved state dict, or {} if file is missing / unreadable."""
        try:
            with open(_STATE_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def save_state(self) -> None:
        """Write current control values to breadth_state.json."""
        unchecked = [t for t, v in self._srs_etf_vars.items() if not v.get()]
        state = {
            "start_date":       self._start_entry.get().strip(),
            "indicator":        self._indicator_var.get(),
            "sb_strategy":      self._strat_var.get(),
            "sb_index":         self._index_var.get(),
            "sb_tf":            self._tf_var.get(),
            "srs_custom_etfs":  self._srs_custom_etfs,
            "srs_unchecked":    unchecked,
            "srs_tf1":          self._srs_tf1_var.get(),
            "srs_tf2":          self._srs_tf2_var.get(),
            "srs_start1":       self._srs_start1_entry.get().strip(),
            "srs_start2":       self._srs_start2_entry.get().strip(),
            "srs_ma1":          self._srs_ma1_entry.get().strip(),
            "srs_ma2":          self._srs_ma2_entry.get().strip(),
        }
        with open(_STATE_PATH, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

    # ── Left panel ─────────────────────────────────────────────────────────────

    def _build_left_panel(self) -> None:
        """Build the controls column on the left side of the panel."""
        left = ctk.CTkFrame(self, fg_color="#ffffff", width=220,
                            corner_radius=0, border_width=1,
                            border_color="#e0e0e0")
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        # Title
        ctk.CTkLabel(
            left,
            text="Market Breadth",
            font=("Arial", 13, "bold"),
            text_color="#111111",
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(14, 10), sticky="w")

        # Start date
        ctk.CTkLabel(left, text="Start Date", font=("Arial", 10),
                     text_color="#555555").grid(
            row=1, column=0, padx=12, pady=(0, 2), sticky="w")

        self._start_entry = ctk.CTkEntry(
            left, width=150,
            fg_color="#f5f5f5", border_color="#cccccc",
            text_color="#111111", font=("Arial", 11))
        self._start_entry.grid(row=2, column=0, columnspan=2,
                               padx=12, pady=(0, 14), sticky="ew")
        self._start_entry.insert(0, self._start_date_default)

        # Index universe selector — applies to the breadth indicators AND the
        # Strategy-Breadth scan. Hidden for Relative Strength (uses its own pair).
        self._index_frame = ctk.CTkFrame(left, fg_color="transparent")
        self._index_frame.grid(row=3, column=0, columnspan=2,
                               padx=12, pady=(0, 12), sticky="ew")
        self._index_frame.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self._index_frame, text="Index Universe", font=("Arial", 10),
                     text_color="#555555").grid(
            row=0, column=0, padx=0, pady=(0, 2), sticky="w")
        _index0 = self._index_default if self._index_default in INDEX_NAMES else INDEX_NAMES[0]
        self._index_var = ctk.StringVar(value=_index0)
        self._index_menu = ctk.CTkOptionMenu(
            self._index_frame, variable=self._index_var, values=list(INDEX_NAMES),
            fg_color="#ffffff", button_color="#1565c0",
            button_hover_color="#1976d2", text_color="#111111",
            dropdown_fg_color="#ffffff", dropdown_text_color="#111111",
            font=("Arial", 11))
        self._index_menu.grid(row=1, column=0, padx=0, pady=0, sticky="ew")

        # Indicator label
        ctk.CTkLabel(left, text="Indicator", font=("Arial", 10),
                     text_color="#555555").grid(
            row=4, column=0, padx=12, pady=(0, 4), sticky="w")

        # Radio buttons stacked vertically — one per indicator
        self._indicator_var = ctk.StringVar(value=self._indicator_default)
        radio_frame = ctk.CTkFrame(left, fg_color="#f5f5f5", corner_radius=6)
        radio_frame.grid(row=5, column=0, columnspan=2,
                         padx=12, pady=(0, 12), sticky="ew")
        for ind in _INDICATORS:
            ctk.CTkRadioButton(
                radio_frame,
                text=ind,
                variable=self._indicator_var,
                value=ind,
                command=lambda v=ind: self._on_indicator_change(v),
                font=("Arial", 11),
                text_color="#111111",
                fg_color="#1565c0",
                hover_color="#1976d2",
            ).pack(anchor="w", padx=10, pady=4)

        # Relative Strength pair frame (shown only for "Relative Strength")
        self._rs_frame = ctk.CTkFrame(left, fg_color="#f0f4ff",
                                      corner_radius=6, border_width=1,
                                      border_color="#c5cae9")
        self._rs_frame.grid(row=6, column=0, columnspan=2,
                            padx=12, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(self._rs_frame, text="Symbol A",
                     font=("Arial", 9), text_color="#555555"
                     ).grid(row=0, column=0, padx=8, pady=(6, 2), sticky="w")
        self._sym_a_entry = ctk.CTkEntry(
            self._rs_frame, width=130,
            fg_color="#ffffff", border_color="#cccccc",
            text_color="#111111", font=("Arial", 11))
        self._sym_a_entry.grid(row=1, column=0, padx=8, pady=(0, 4), sticky="ew")
        self._sym_a_entry.insert(0, "SPY")

        ctk.CTkLabel(self._rs_frame, text="Symbol B",
                     font=("Arial", 9), text_color="#555555"
                     ).grid(row=2, column=0, padx=8, pady=(4, 2), sticky="w")
        self._sym_b_entry = ctk.CTkEntry(
            self._rs_frame, width=130,
            fg_color="#ffffff", border_color="#cccccc",
            text_color="#111111", font=("Arial", 11))
        self._sym_b_entry.grid(row=3, column=0, padx=8, pady=(0, 4), sticky="ew")
        self._sym_b_entry.insert(0, "QQQ")

        ctk.CTkLabel(self._rs_frame, text="MA Period",
                     font=("Arial", 9), text_color="#555555"
                     ).grid(row=4, column=0, padx=8, pady=(4, 2), sticky="w")
        self._rs_ma_entry = ctk.CTkEntry(
            self._rs_frame, width=130,
            fg_color="#ffffff", border_color="#cccccc",
            text_color="#111111", font=("Arial", 11))
        self._rs_ma_entry.grid(row=5, column=0, padx=8, pady=(0, 4), sticky="ew")
        self._rs_ma_entry.insert(0, "42")

        ctk.CTkLabel(self._rs_frame, text="Timeframe",
                     font=("Arial", 9), text_color="#555555"
                     ).grid(row=6, column=0, padx=8, pady=(4, 2), sticky="w")
        self._rs_tf_var = ctk.StringVar(value="1d")
        self._rs_tf_menu = ctk.CTkOptionMenu(
            self._rs_frame, variable=self._rs_tf_var,
            values=["1d", "1wk", "1mo"],
            fg_color="#ffffff", button_color="#1565c0",
            button_hover_color="#1976d2", text_color="#111111",
            dropdown_fg_color="#ffffff", dropdown_text_color="#111111",
            font=("Arial", 11))
        self._rs_tf_menu.grid(row=7, column=0, padx=8, pady=(0, 8), sticky="ew")

        # Strategy-Breadth controls frame (shown only for "Strategy Breadth")
        self._sb_frame = ctk.CTkFrame(left, fg_color="#f0fff4",
                                      corner_radius=6, border_width=1,
                                      border_color="#b7e4c7")
        self._sb_frame.grid(row=7, column=0, columnspan=2,
                            padx=12, pady=(0, 10), sticky="ew")
        self._sb_frame.grid_columnconfigure(0, weight=1)

        _sb_dd_kw = dict(fg_color="#ffffff", button_color="#2e7d32",
                         button_hover_color="#388e3c", text_color="#111111",
                         dropdown_fg_color="#ffffff", dropdown_text_color="#111111",
                         font=("Arial", 11))

        ctk.CTkLabel(self._sb_frame, text="Strategy",
                     font=("Arial", 9), text_color="#555555"
                     ).grid(row=0, column=0, padx=8, pady=(6, 2), sticky="w")
        _strats = _list_strategy_names() or ["(no strategies)"]
        _strat0 = self._strat_default if self._strat_default in _strats else _strats[0]
        self._strat_var = ctk.StringVar(value=_strat0)
        self._strat_menu = ctk.CTkOptionMenu(
            self._sb_frame, variable=self._strat_var, values=_strats, **_sb_dd_kw)
        self._strat_menu.grid(row=1, column=0, padx=8, pady=(0, 4), sticky="ew")

        # NOTE: the index universe selector lives in the shared controls above
        # (self._index_var) and is reused here — no duplicate dropdown.
        ctk.CTkLabel(self._sb_frame, text="Timeframe",
                     font=("Arial", 9), text_color="#555555"
                     ).grid(row=2, column=0, padx=8, pady=(4, 2), sticky="w")
        _tf0 = self._tf_default if self._tf_default in _SCAN_TIMEFRAMES else _SCAN_TIMEFRAMES[0]
        self._tf_var = ctk.StringVar(value=_tf0)
        self._tf_menu = ctk.CTkOptionMenu(
            self._sb_frame, variable=self._tf_var,
            values=list(_SCAN_TIMEFRAMES), **_sb_dd_kw)
        self._tf_menu.grid(row=3, column=0, padx=8, pady=(0, 8), sticky="ew")

        # Load button
        self._load_btn = ctk.CTkButton(
            left, text="▶  Load Data",
            font=("Arial", 12, "bold"),
            fg_color="#1565c0", hover_color="#1976d2",
            text_color="#ffffff",
            height=36,
            command=self._on_load,
        )
        self._load_btn.grid(row=8, column=0, columnspan=2,
                            padx=12, pady=(0, 10), sticky="ew")

        # Progress bar (hidden until loading)
        self._progress = ctk.CTkProgressBar(left, mode="indeterminate",
                                            width=196, height=6,
                                            progress_color="#1565c0")
        self._progress.grid(row=9, column=0, columnspan=2,
                            padx=12, pady=(0, 4), sticky="ew")
        self._progress.grid_remove()

        # Error label (hidden until an error occurs)
        self._error_lbl = ctk.CTkLabel(
            left, text="", wraplength=190,
            font=("Arial", 9), text_color="#dc3545",
            justify="left")
        self._error_lbl.grid(row=10, column=0, columnspan=2,
                             padx=12, pady=(0, 8), sticky="ew")
        self._error_lbl.grid_remove()

        left.grid_columnconfigure(0, weight=1)

    # ── Sector RS Scan helpers ─────────────────────────────────────────────────

    # ── SRS Preset helpers ─────────────────────────────────────────────────────

    def _srs_load_presets(self) -> dict[str, dict]:
        try:
            return json.loads(_SRS_PRESETS_PATH.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _srs_save_presets(self) -> None:
        _SRS_PRESETS_PATH.write_text(
            json.dumps(self._srs_presets, indent=2, ensure_ascii=False),
            encoding="utf-8")

    def _srs_refresh_preset_menu(self) -> None:
        names = list(self._srs_presets.keys())
        opts  = ["— select —"] + names
        self._srs_preset_menu.configure(values=opts)
        if self._srs_preset_var.get() not in opts:
            self._srs_preset_var.set("— select —")

    def _srs_current_settings(self) -> dict:
        try:
            ma1 = max(1, int(self._srs_ma1_entry.get().strip()))
        except ValueError:
            ma1 = 42
        try:
            ma2 = max(1, int(self._srs_ma2_entry.get().strip()))
        except ValueError:
            ma2 = 42
        return {
            "benchmark": self._srs_bench_entry.get().strip().upper() or "SPY",
            "tf1":       self._srs_tf1_var.get(),
            "start1":    self._srs_start1_entry.get().strip(),
            "ma1":       ma1,
            "tf2":       self._srs_tf2_var.get(),
            "start2":    self._srs_start2_entry.get().strip(),
            "ma2":       ma2,
        }

    def _srs_apply_settings(self, s: dict) -> None:
        self._srs_bench_entry.delete(0, "end")
        self._srs_bench_entry.insert(0, s.get("benchmark", "SPY"))
        self._srs_tf1_var.set(s.get("tf1", "1wk"))
        self._srs_start1_entry.delete(0, "end")
        self._srs_start1_entry.insert(0, s.get("start1", "2010-01-01"))
        self._srs_ma1_entry.delete(0, "end")
        self._srs_ma1_entry.insert(0, str(s.get("ma1", 42)))
        self._srs_tf2_var.set(s.get("tf2", "1d"))
        self._srs_start2_entry.delete(0, "end")
        self._srs_start2_entry.insert(0, s.get("start2", "2020-01-01"))
        self._srs_ma2_entry.delete(0, "end")
        self._srs_ma2_entry.insert(0, str(s.get("ma2", 42)))

    def _srs_save_preset(self) -> None:
        name = self._srs_preset_name_entry.get().strip()
        if not name:
            return
        self._srs_presets[name] = self._srs_current_settings()
        self._srs_save_presets()
        self._srs_refresh_preset_menu()
        self._srs_preset_var.set(name)
        self._srs_preset_name_entry.delete(0, "end")

    def _srs_apply_preset(self, name: str) -> None:
        if name == "— select —" or name not in self._srs_presets:
            return
        self._srs_apply_settings(self._srs_presets[name])

    def _srs_delete_preset(self) -> None:
        name = self._srs_preset_var.get()
        if name == "— select —" or name not in self._srs_presets:
            return
        del self._srs_presets[name]
        self._srs_save_presets()
        self._srs_refresh_preset_menu()

    # ── Panel visibility ───────────────────────────────────────────────────────

    def _show_srs_controls(self) -> None:
        """Pack the SRS controls bar above the chart frame (re-orders if needed)."""
        self._chart_frame.pack_forget()
        self._srs_controls.pack(fill="x")
        self._chart_frame.pack(fill="both", expand=True)

    def _srs_add_checkbox(self, ticker: str) -> None:
        """Append a checkbox row for *ticker* to the scrollable ETF list."""
        ticker = ticker.upper().strip()
        if ticker in self._srs_etf_vars:
            return
        var = ctk.BooleanVar(value=ticker not in self._srs_unchecked_set)
        self._srs_etf_vars[ticker] = var
        label = self._srs_etf_to_sector.get(ticker, "")
        display = f"{ticker}  {label}" if label else ticker
        ctk.CTkCheckBox(
            self._srs_list_frame,
            text=display,
            variable=var,
            font=("Arial", 10),
            text_color="#e5e5ea",
            fg_color="#e65100",
            hover_color="#f57c00",
            checkmark_color="#ffffff",
        ).pack(anchor="w", padx=4, pady=2)

    def _srs_on_add(self) -> None:
        """Add a custom ETF ticker entered by the user to the checklist."""
        ticker = self._srs_add_entry.get().strip().upper()
        if not ticker:
            return
        if ticker not in self._srs_custom_etfs:
            self._srs_custom_etfs.append(ticker)
            self._srs_all_etfs.append(ticker)
        self._srs_add_checkbox(ticker)
        self._srs_add_entry.delete(0, "end")

    # ── Right panel ────────────────────────────────────────────────────────────

    def _build_right_panel(self) -> None:
        """Build the right side: SRS controls bar (hidden) + chart area + dashboard."""
        self._right = ctk.CTkFrame(self, fg_color="#1c1c1e", corner_radius=0)
        self._right.pack(side="left", fill="both", expand=True)

        # ── Sector RS Scan controls bar (top, shown only when SRS is active) ──
        self._srs_controls = ctk.CTkFrame(
            self._right, fg_color="#252528", corner_radius=0,
            border_width=1, border_color="#3a3a3c")
        # NOT packed yet — shown via _show_srs_controls()

        _lbl  = dict(font=("Arial", 9),  text_color="#aaaaaa")
        _lbl8 = dict(font=("Arial", 8),  text_color="#777777")
        _lbl9b= dict(font=("Arial", 9, "bold"), text_color="#e5e5ea")
        _ent  = dict(fg_color="#1c1c1e", border_color="#3a3a3c",
                     text_color="#e5e5ea", font=("Arial", 11))
        _dd   = dict(values=["1d", "1wk", "1mo"],
                     fg_color="#1c1c1e", button_color="#e65100",
                     button_hover_color="#f57c00", text_color="#e5e5ea",
                     dropdown_fg_color="#2c2c2e", dropdown_text_color="#e5e5ea",
                     font=("Arial", 11), width=80)

        self._srs_controls.grid_columnconfigure((1, 2), weight=1)
        self._srs_controls.grid_columnconfigure(3, weight=2)

        # Col 0 — Benchmark
        bench_col = ctk.CTkFrame(self._srs_controls, fg_color="transparent")
        bench_col.grid(row=0, column=0, padx=(12, 8), pady=8, sticky="nsew")
        ctk.CTkLabel(bench_col, text="Benchmark", **_lbl9b).pack(anchor="w")
        self._srs_bench_entry = ctk.CTkEntry(bench_col, width=80, **_ent)
        self._srs_bench_entry.pack(fill="x", pady=(4, 0))
        self._srs_bench_entry.insert(0, "SPY")

        # Col 1 & 2 — TF1 / TF2
        for col, (tf_def, start_def, ma_def, label) in enumerate([
            (self._srs_tf1_default, self._srs_start1_default,
             self._srs_ma1_default, "Timeframe 1"),
            (self._srs_tf2_default, self._srs_start2_default,
             self._srs_ma2_default, "Timeframe 2"),
        ], start=1):
            tf_col = ctk.CTkFrame(self._srs_controls, fg_color="#1e1e21",
                                   corner_radius=6)
            tf_col.grid(row=0, column=col, padx=4, pady=8, sticky="nsew")
            tf_col.grid_columnconfigure((0, 1), weight=1)

            ctk.CTkLabel(tf_col, text=label, **_lbl9b).grid(
                row=0, column=0, columnspan=2, padx=8, pady=(6, 4), sticky="w")

            ctk.CTkLabel(tf_col, text="Interval", **_lbl).grid(
                row=1, column=0, padx=8, pady=(0, 2), sticky="w")
            ctk.CTkLabel(tf_col, text="Start", **_lbl).grid(
                row=1, column=1, padx=(4, 8), pady=(0, 2), sticky="w")

            tf_var = ctk.StringVar(value=tf_def)
            ctk.CTkOptionMenu(tf_col, variable=tf_var, **_dd).grid(
                row=2, column=0, padx=(8, 4), pady=(0, 4), sticky="ew")
            start_ent = ctk.CTkEntry(tf_col, width=95, **_ent)
            start_ent.grid(row=2, column=1, padx=(4, 8), pady=(0, 4), sticky="ew")
            start_ent.insert(0, start_def)

            ctk.CTkLabel(tf_col, text="MA Period", **_lbl).grid(
                row=3, column=0, columnspan=2, padx=8, pady=(0, 2), sticky="w")
            ma_ent = ctk.CTkEntry(tf_col, width=60, **_ent)
            ma_ent.grid(row=4, column=0, columnspan=2,
                        padx=8, pady=(0, 8), sticky="w")
            ma_ent.insert(0, str(ma_def))

            if col == 1:
                self._srs_tf1_var      = tf_var
                self._srs_start1_entry = start_ent
                self._srs_ma1_entry    = ma_ent
            else:
                self._srs_tf2_var      = tf_var
                self._srs_start2_entry = start_ent
                self._srs_ma2_entry    = ma_ent

        # Col 3 — ETF list + Add
        etf_col = ctk.CTkFrame(self._srs_controls, fg_color="transparent")
        etf_col.grid(row=0, column=3, padx=(4, 12), pady=8, sticky="nsew")
        etf_col.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(etf_col, text="ETFs to scan", **_lbl9b).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        self._srs_list_frame = ctk.CTkScrollableFrame(
            etf_col, fg_color="#1c1c1e", height=100,
            scrollbar_button_color="#3a3a3c",
            scrollbar_button_hover_color="#555555")
        self._srs_list_frame.grid(row=1, column=0, columnspan=2,
                                   sticky="ew", pady=(0, 4))
        self._srs_list_frame.grid_columnconfigure(0, weight=1)

        for ticker in self._srs_all_etfs:
            self._srs_add_checkbox(ticker)

        add_row = ctk.CTkFrame(etf_col, fg_color="transparent")
        add_row.grid(row=2, column=0, columnspan=2, sticky="ew")
        add_row.grid_columnconfigure(0, weight=1)
        self._srs_add_entry = ctk.CTkEntry(
            add_row, placeholder_text="ticker", **_ent)
        self._srs_add_entry.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        ctk.CTkButton(
            add_row, text="+ Add", width=60,
            fg_color="#e65100", hover_color="#f57c00",
            text_color="#ffffff", font=("Arial", 10, "bold"),
            command=self._srs_on_add,
        ).grid(row=0, column=1)

        # ── Preset strip (row 1, spans all columns) ───────────────────────────
        preset_strip = ctk.CTkFrame(
            self._srs_controls, fg_color="#1a1a1d", corner_radius=0)
        preset_strip.grid(row=1, column=0, columnspan=4,
                          padx=0, pady=0, sticky="ew")
        preset_strip.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(preset_strip, text="Preset:",
                     font=("Arial", 10), text_color="#aaaaaa"
                     ).grid(row=0, column=0, padx=(12, 6), pady=6, sticky="w")

        self._srs_preset_var = ctk.StringVar(value="— select —")
        self._srs_preset_menu = ctk.CTkOptionMenu(
            preset_strip,
            variable=self._srs_preset_var,
            values=["— select —"],
            fg_color="#2c2c2e", button_color="#3a3a3c",
            button_hover_color="#555555", text_color="#e5e5ea",
            dropdown_fg_color="#2c2c2e", dropdown_text_color="#e5e5ea",
            font=("Arial", 10), width=160,
            command=self._srs_apply_preset,
        )
        self._srs_preset_menu.grid(row=0, column=1, padx=(0, 6), pady=6, sticky="w")

        ctk.CTkButton(
            preset_strip, text="✕ Delete", width=70,
            fg_color="#3a3a3c", hover_color="#5a2a2a",
            text_color="#aaaaaa", font=("Arial", 9),
            command=self._srs_delete_preset,
        ).grid(row=0, column=2, padx=(0, 20), pady=6)

        # separator (visual)
        ctk.CTkFrame(preset_strip, width=1, height=22,
                     fg_color="#3a3a3c", corner_radius=0
                     ).grid(row=0, column=3, padx=(0, 16), pady=6)

        self._srs_preset_name_entry = ctk.CTkEntry(
            preset_strip, width=140, placeholder_text="preset name",
            fg_color="#1c1c1e", border_color="#3a3a3c",
            text_color="#e5e5ea", font=("Arial", 10))
        self._srs_preset_name_entry.grid(row=0, column=4, padx=(0, 6), pady=6)

        ctk.CTkButton(
            preset_strip, text="💾 Save", width=70,
            fg_color="#1b5e20", hover_color="#2e7d32",
            text_color="#e5e5ea", font=("Arial", 9, "bold"),
            command=self._srs_save_preset,
        ).grid(row=0, column=5, padx=(0, 12), pady=6)

        self._srs_presets: dict[str, dict] = self._srs_load_presets()
        self._srs_refresh_preset_menu()

        # Force CTk canvas initialisation, then hide until SRS is selected.
        self._srs_controls.pack(fill="x")
        self._srs_controls.pack_forget()

        # ── Chart container ────────────────────────────────────────────────────
        self._chart_frame = ctk.CTkFrame(self._right, fg_color=_DARK_BG,
                                         corner_radius=0)
        self._chart_frame.pack(fill="both", expand=True, padx=0, pady=0)

        # Placeholder label shown before first load
        self._placeholder = ctk.CTkLabel(
            self._chart_frame,
            text="Pick an index, date range and click  ▶  Load Data\n(downloads all index components — full NYSE/NASDAQ take several minutes)",
            font=("Arial", 13), text_color="#555555",
        )
        self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

    def _build_dashboard(self) -> None:
        """Build the bottom dashboard strip with 6 metric pairs."""
        dash = ctk.CTkFrame(self._right, fg_color="#111111",
                            height=70, corner_radius=0)
        dash.pack(fill="x", side="bottom")
        dash.pack_propagate(False)

        metrics = [
            ("A/D Line",  "ad_line"),
            ("McC.Osc",   "mcclellan_osc"),
            ("Summation", "summation_index"),
            ("New Highs", "nh_count"),
            ("New Lows",  "nl_count"),
            ("NH/NL Idx", "nhnl_index"),
            ("UpVol %",   "upvol_pct"),
        ]

        self._dash_values: dict[str, ctk.CTkLabel] = {}

        for col_idx, (label_text, key) in enumerate(metrics):
            cell = ctk.CTkFrame(dash, fg_color="transparent")
            cell.grid(row=0, column=col_idx, padx=0, pady=8, sticky="nsew")

            ctk.CTkLabel(
                cell,
                text=label_text,
                font=("Arial", 9),
                text_color="#888888",
            ).pack()

            val_lbl = ctk.CTkLabel(
                cell,
                text="—",
                font=("Arial", 12, "bold"),
                text_color="#e5e5ea",
            )
            val_lbl.pack()
            self._dash_values[key] = val_lbl

        for i in range(len(metrics)):
            dash.grid_columnconfigure(i, weight=1)

    # ── Event handlers ─────────────────────────────────────────────────────────

    @staticmethod
    def _kind_of(indicator: str) -> str:
        """Map an indicator name to its data 'kind' (drives cache compatibility)."""
        if indicator == "Relative Strength":
            return "rs"
        if indicator == "Sector RS Scan":
            return "srs"
        if indicator == "Strategy Breadth":
            return "strategy"
        return "breadth"

    def _on_indicator_change(self, value: str) -> None:
        """Show/hide the per-mode control frames; re-render only if compatible."""
        kind = self._kind_of(value)

        # Toggle the contextual control frames.
        if kind == "rs":
            self._rs_frame.grid()
        else:
            self._rs_frame.grid_remove()
        if kind == "srs":
            self._show_srs_controls()
        else:
            self._srs_controls.pack_forget()
        if kind == "strategy":
            self._sb_frame.grid()
        else:
            self._sb_frame.grid_remove()
        # Index universe applies to breadth + strategy only.
        if kind in ("rs", "srs"):
            self._index_frame.grid_remove()
        else:
            self._index_frame.grid()

        # Nothing loaded yet — keep the intro placeholder, just toggle frames.
        if not self._cache:
            return

        if kind in self._cache:
            # This function is already loaded — re-render its cached result
            # instantly (no reload), respecting the current sub-indicator.
            self._draw_from_cache(kind)
        else:
            # This function hasn't been loaded yet — clear chart, prompt a load.
            self._prompt_load()

    def _on_load(self) -> None:
        """
        Kick off data fetch in a background thread.

        Steps:
          1. Show progress bar, disable Load button, clear errors.
          2. Submit fetch + calc work to the thread pool.
          3. Schedule _render or _show_error on the main thread via after(0).
          4. Always re-enable Load button + hide progress bar in _finish_load.
        """
        self._error_lbl.grid_remove()
        self._load_btn.configure(state="disabled")

        start  = self._start_entry.get().strip() or "2015-01-01"
        end    = date.today().isoformat()
        ind    = self._indicator_var.get()
        sym_a  = self._sym_a_entry.get().strip().upper()
        sym_b  = self._sym_b_entry.get().strip().upper()
        try:
            rs_ma_period = max(1, int(self._rs_ma_entry.get().strip()))
        except ValueError:
            rs_ma_period = 42
        rs_interval = self._rs_tf_var.get()
        index_name = self._index_var.get()
        # Remember the universe used for this load so the chart can label it.
        self._breadth_index = index_name

        if ind == "Strategy Breadth":
            self._start_strategy_scan()
            return

        if ind == "Sector RS Scan":
            self._start_sector_rs_scan(start, end)
            return

        # Indeterminate spinner for the (single-shot) breadth / RS downloads.
        self._progress.configure(mode="indeterminate")
        self._progress.grid()
        self._progress.start()

        def _worker() -> None:
            try:
                if ind == "Relative Strength":
                    df = calc_relative_strength(sym_a, sym_b, start, end,
                                                ma_period=rs_ma_period,
                                                interval=rs_interval)
                    self.after(0, self._render, df, {})
                else:
                    df = fetch_nyse_breadth(start, end, index_name)
                    df = calc_mcclellan(df)
                    df = calc_nhnl(df)
                    # Drop the pre-start seeding buffer now that the EMA /
                    # cumulative columns have been warmed up across it.
                    df = df.loc[start:]
                    snap = get_latest_snapshot(df)
                    self.after(0, self._render, df, snap)
            except ValueError as exc:
                self.after(0, self._show_error, str(exc))
            except Exception as exc:
                self.after(0, self._show_error,
                           f"Unexpected error: {type(exc).__name__}: {exc}")
            finally:
                self.after(0, self._finish_load)

        self._executor.submit(_worker)

    def _start_sector_rs_scan(self, _unused_start: str, _unused_end: str) -> None:
        """Run two TF scans in parallel, merge by ticker, render combined table."""
        checked = [t for t, v in self._srs_etf_vars.items() if v.get()]
        if not checked:
            self._show_error("No ETFs selected — check at least one.")
            self._finish_load()
            return

        benchmark = self._srs_bench_entry.get().strip().upper() or "SPY"
        try:
            ma1 = max(1, int(self._srs_ma1_entry.get().strip()))
        except ValueError:
            ma1 = 42
        try:
            ma2 = max(1, int(self._srs_ma2_entry.get().strip()))
        except ValueError:
            ma2 = 42
        tf1    = self._srs_tf1_var.get()
        tf2    = self._srs_tf2_var.get()
        start1 = self._srs_start1_entry.get().strip() or "2010-01-01"
        start2 = self._srs_start2_entry.get().strip() or "2020-01-01"
        labels = self._srs_etf_to_sector
        # Always scan up to today — SRS is a real-time snapshot, not historical.
        import datetime as _dt
        today  = _dt.date.today().strftime("%Y-%m-%d")

        self._progress.configure(mode="indeterminate")
        self._progress.grid()
        self._progress.start()

        def _worker() -> None:
            try:
                from concurrent.futures import ThreadPoolExecutor as _TPE
                with _TPE(max_workers=2) as pool:
                    f1 = pool.submit(calc_sector_rs_scan, checked, benchmark,
                                     start1, today, ma1, tf1, labels)
                    f2 = pool.submit(calc_sector_rs_scan, checked, benchmark,
                                     start2, today, ma2, tf2, labels)
                    res_tf1 = f1.result()
                    res_tf2 = f2.result()

                merged = _merge_srs_results(res_tf1, res_tf2)
                meta   = {
                    "benchmark": benchmark,
                    "ma1":    ma1,  "ma2":    ma2,
                    "tf1":    tf1,  "tf2":    tf2,
                    "start1": start1, "start2": start2,
                }
                self.after(0, self._render, merged, meta)
            except Exception as exc:
                self.after(0, self._show_error,
                           f"Sector RS Scan failed: {type(exc).__name__}: {exc}")
            finally:
                self.after(0, self._finish_load)

        self._executor.submit(_worker)

    def _start_strategy_scan(self) -> None:
        """Run the selected strategy across the whole index in the background."""
        if self._app is None or not hasattr(self._app, "run_index_strategy_breadth"):
            self._show_error("Strategy scan unavailable: engine not connected.")
            self._finish_load()
            return

        strat = self._strat_var.get()
        if not strat or strat == "(no strategies)":
            self._show_error("No strategy selected — create one first.")
            self._finish_load()
            return

        index_name = self._index_var.get()
        tf         = self._tf_var.get()

        self._scan_cancelled = False
        self._progress.configure(mode="determinate")
        self._progress.set(0)
        self._progress.grid()
        self._placeholder.configure(text=f"Preparing scan of {index_name}…")
        self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

        def _progress_cb(done: int, total: int) -> None:
            self.after(0, self._update_scan_progress, done, total, index_name)

        def _worker() -> None:
            try:
                universe = get_index_universe(index_name)
                result = self._app.run_index_strategy_breadth(
                    universe, strat, tf,
                    progress_cb=_progress_cb,
                    should_cancel=lambda: self._scan_cancelled,
                )
                result["index"] = index_name
                self.after(0, self._render, result, {})
            except ValueError as exc:
                self.after(0, self._show_error, str(exc))
            except Exception as exc:
                logger.exception("Strategy breadth scan failed")
                self.after(0, self._show_error,
                           f"Unexpected error: {type(exc).__name__}: {exc}")
            finally:
                self.after(0, self._finish_load)

        self._executor.submit(_worker)

    def _update_scan_progress(self, done: int, total: int, index_name: str) -> None:
        """Update the determinate progress bar + placeholder during a scan."""
        try:
            self._progress.set(done / total if total else 0)
            self._placeholder.configure(
                text=f"Scanning {index_name}…  {done}/{total} symbols")
        except Exception:
            pass

    def _finish_load(self) -> None:
        """Re-enable controls after load completes (success or failure)."""
        try:
            self._progress.stop()
        except Exception:
            pass
        self._progress.grid_remove()
        self._load_btn.configure(state="normal")

    # ── Rendering ──────────────────────────────────────────────────────────────

    def _prompt_load(self) -> None:
        """Clear the chart and prompt a load for a not-yet-loaded function."""
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None
        if self._sb_container is not None:
            self._sb_container.destroy()
            self._sb_container = None
        if self._srs_container is not None:
            self._srs_container.destroy()
            self._srs_container = None
        self._placeholder.configure(
            text="This view isn't loaded yet.\nClick  ▶  Load Data to fetch it."
        )
        self._placeholder.place(relx=0.5, rely=0.5, anchor="center")

    def _render(self, df: object, snapshot: dict) -> None:
        """
        Cache a freshly-loaded result under its kind, then draw it.

        Called on the main thread via after(0, ...) from a worker. Each kind
        keeps its own cache slot so switching indicators later re-renders
        instantly without a reload.
        """
        ind  = self._indicator_var.get()
        kind = self._kind_of(ind)
        entry: dict = {"df": df, "snapshot": snapshot}
        if kind == "breadth":
            # Remember the universe so the chart can re-label on a later switch.
            entry["index"] = getattr(self, "_breadth_index", "S&P 500")
        self._cache[kind] = entry
        self._draw_from_cache(kind)

    def _draw_from_cache(self, kind: str) -> None:
        """
        Destroy any existing figure and draw *kind*'s cached result.

        Drives both fresh loads (via _render) and indicator switches back to an
        already-loaded function. The current sub-indicator is honoured, so the
        four breadth views share one cache slot but draw distinct charts.
        """
        entry = self._cache.get(kind)
        if entry is None:
            return
        df       = entry["df"]
        snapshot = entry["snapshot"]
        if kind == "breadth":
            self._breadth_index = entry.get("index", "S&P 500")

        # Hide placeholder after first successful render
        self._placeholder.place_forget()

        # Destroy previous figure to avoid memory leaks
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None
        # Destroy the Strategy-Breadth split layout (figure + entries table)
        if self._sb_container is not None:
            self._sb_container.destroy()
            self._sb_container = None
        if self._srs_container is not None:
            self._srs_container.destroy()
            self._srs_container = None

        ind = self._indicator_var.get()
        if ind == "Strategy Breadth":
            self._draw_strategy_breadth(df)
        elif ind == "Relative Strength":
            self._draw_relative_strength(df)
        elif ind == "Sector RS Scan":
            self._draw_sector_rs_scan(df, snapshot)
        else:
            self._draw_breadth_indicator(df, ind)

        if snapshot:
            self._update_dashboard(snapshot)

    def _draw_breadth_indicator(self, df: object, indicator: str) -> None:
        """Draw a two-subplot chart: SPY price on top, selected indicator below."""
        fig, (ax_price, ax_ind) = plt.subplots(
            2, 1, figsize=(9, 6), sharex=True,
            gridspec_kw={"height_ratios": [1, 1.4]},
        )
        self._apply_chart_theme(fig, [ax_price, ax_ind])

        # Top subplot — broad-market price proxy for the chosen universe
        _idx   = getattr(self, "_breadth_index", "S&P 500")
        _proxy = get_index_proxy(_idx)
        ax_price.plot(df.index, df["NYA_Close"], color="#aaaaaa",
                      linewidth=1.2, label=f"{_idx} ({_proxy})")
        ax_price.set_ylabel(_proxy, color=_DARK_TEXT, fontsize=9)
        ax_price.legend(loc="upper left", fontsize=8,
                        facecolor=_DARK_AX, labelcolor=_DARK_TEXT,
                        edgecolor=_DARK_GRID)

        # Bottom subplot — selected indicator
        if indicator == "A/D Line":
            self._plot_ad_line(ax_ind, df)
        elif indicator == "McClellan Osc":
            self._plot_mcclellan_osc(ax_ind, df)
        elif indicator == "Summation Index":
            self._plot_summation(ax_ind, df)
        elif indicator == "NH/NL Index":
            self._plot_nhnl(ax_ind, df)
        # X-axis date formatting
        locator   = mdates.AutoDateLocator()
        formatter = mdates.AutoDateFormatter(locator)
        ax_ind.xaxis.set_major_locator(locator)
        ax_ind.xaxis.set_major_formatter(formatter)
        fig.autofmt_xdate(rotation=30, ha="right")

        fig.tight_layout(pad=1.2)
        self._embed_figure(fig)

    def _plot_ad_line(self, ax: object, df: object) -> None:
        """Plot the Advance-Decline Line as a solid line with zero reference."""
        y = df["ad_line"]
        ax.plot(df.index, y, color=_ACCENT_G, linewidth=1.2,
                label="Advance-Decline Line")
        ax.axhline(0, color=_DARK_GRID, linewidth=0.8, linestyle="--")
        ax.set_ylabel("A/D Line", color=_DARK_TEXT, fontsize=9)
        ax.legend(loc="upper left", fontsize=8,
                  facecolor=_DARK_AX, labelcolor=_DARK_TEXT,
                  edgecolor=_DARK_GRID)

    def _plot_mcclellan_osc(self, ax: object, df: object) -> None:
        """Plot McClellan Oscillator as a line with green/red fill around zero."""
        y = df["mcclellan_osc"]
        ax.plot(df.index, y, color=_ACCENT_B, linewidth=1.0,
                label="McClellan Oscillator")
        ax.fill_between(df.index, y, 0,
                        where=(y >= 0), facecolor=_ACCENT_G, alpha=0.3)
        ax.fill_between(df.index, y, 0,
                        where=(y < 0),  facecolor=_ACCENT_R, alpha=0.3)
        ax.axhline(0, color=_DARK_GRID, linewidth=0.8, linestyle="--")
        ax.set_ylabel("McClellan Osc", color=_DARK_TEXT, fontsize=9)
        ax.legend(loc="upper left", fontsize=8,
                  facecolor=_DARK_AX, labelcolor=_DARK_TEXT,
                  edgecolor=_DARK_GRID)

    def _plot_summation(self, ax: object, df: object) -> None:
        """Plot McClellan Summation Index with fill from zero."""
        y = df["summation_index"]
        ax.plot(df.index, y, color=_ACCENT_Y, linewidth=1.0,
                label="Summation Index")
        ax.fill_between(df.index, y, 0,
                        where=(y >= 0), facecolor=_ACCENT_G, alpha=0.25)
        ax.fill_between(df.index, y, 0,
                        where=(y < 0),  facecolor=_ACCENT_R, alpha=0.25)
        ax.axhline(0, color=_DARK_GRID, linewidth=0.8, linestyle="--")
        ax.set_ylabel("Summation Index", color=_DARK_TEXT, fontsize=9)
        ax.legend(loc="upper left", fontsize=8,
                  facecolor=_DARK_AX, labelcolor=_DARK_TEXT,
                  edgecolor=_DARK_GRID)

    def _plot_nhnl(self, ax: object, df: object) -> None:
        """Plot NH/NL Index as a bar chart with green/red colouring."""
        y = df["nhnl_index"]
        colors = [_ACCENT_G if v >= 0 else _ACCENT_R for v in y]
        ax.bar(df.index, y, color=colors, alpha=0.7,
               width=1.5, label="NH/NL Index (EWM-10)")
        ax.axhline(0, color=_DARK_GRID, linewidth=0.8, linestyle="--")
        ax.set_ylabel("NH/NL Index", color=_DARK_TEXT, fontsize=9)
        ax.legend(loc="upper left", fontsize=8,
                  facecolor=_DARK_AX, labelcolor=_DARK_TEXT,
                  edgecolor=_DARK_GRID)

    def _draw_relative_strength(self, df: object) -> None:
        """Draw RS_Ratio line with its SMA and bullish/bearish fill zones."""
        sym_a     = self._sym_a_entry.get().strip().upper()
        sym_b     = self._sym_b_entry.get().strip().upper()
        tf_label  = self._rs_tf_var.get()
        try:
            ma_period = max(1, int(self._rs_ma_entry.get().strip()))
        except ValueError:
            ma_period = 42

        fig, ax = plt.subplots(1, 1, figsize=(9, 6))
        self._apply_chart_theme(fig, [ax])

        ratio = df["RS_Ratio"]
        ma    = df["RS_MA"]

        ax.plot(df.index, ratio, color=_ACCENT_Y, linewidth=1.2,
                label=f"{sym_a} / {sym_b}")
        ax.plot(df.index, ma, color="#aaaaaa", linewidth=1.0,
                linestyle="--", label=f"SMA({ma_period})")

        ax.fill_between(df.index, ratio, ma,
                        where=(ratio >= ma),
                        facecolor=_ACCENT_G, alpha=0.20, label="Bullish")
        ax.fill_between(df.index, ratio, ma,
                        where=(ratio < ma),
                        facecolor=_ACCENT_R, alpha=0.20, label="Bearish")

        ax.set_title(f"Relative Strength: {sym_a} / {sym_b}  [{tf_label}]",
                     color=_DARK_TEXT, fontsize=11)
        ax.set_ylabel(f"{sym_a} / {sym_b}", color=_DARK_TEXT, fontsize=9)
        ax.legend(loc="upper left", fontsize=8,
                  facecolor=_DARK_AX, labelcolor=_DARK_TEXT,
                  edgecolor=_DARK_GRID)

        locator   = mdates.AutoDateLocator()
        formatter = mdates.AutoDateFormatter(locator)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        fig.autofmt_xdate(rotation=30, ha="right")

        fig.tight_layout(pad=1.2)
        self._embed_figure(fig)

    def _draw_sector_rs_scan(self, results: object, meta: dict) -> None:
        """Render dual-TF Sector RS Scan as a side-by-side scrollable table."""
        rows: list  = results if isinstance(results, list) else []
        benchmark = meta.get("benchmark", "SPY")
        ma1       = meta.get("ma1", 42)
        ma2       = meta.get("ma2", 42)
        tf1       = meta.get("tf1", "1wk")
        tf2       = meta.get("tf2", "1d")
        start1    = meta.get("start1", "")
        start2    = meta.get("start2", "")

        n_both_bull  = sum(1 for r in rows
                           if r.get("tf1") and r["tf1"]["above"]
                           and r.get("tf2") and r["tf2"]["above"])
        n_both_bear  = sum(1 for r in rows
                           if r.get("tf1") and not r["tf1"]["above"]
                           and r.get("tf2") and not r["tf2"]["above"])
        n_mixed      = len(rows) - n_both_bull - n_both_bear

        container = ctk.CTkFrame(self._chart_frame, fg_color=_DARK_BG,
                                 corner_radius=0)
        container.pack(fill="both", expand=True)
        self._srs_container = container

        # ── Summary bar ──────────────────────────────────────────────────────
        summary = ctk.CTkFrame(container, fg_color="#111111", height=44,
                               corner_radius=0)
        summary.pack(fill="x")
        summary.pack_propagate(False)
        tf1_lbl = f"{tf1}  MA({ma1})  from {start1}" if start1 else f"{tf1} MA({ma1})"
        tf2_lbl = f"{tf2}  MA({ma2})  from {start2}" if start2 else f"{tf2} MA({ma2})"
        title_txt = (
            f"Sector RS Scan  vs {benchmark}   "
            f"[{tf1_lbl}]  /  [{tf2_lbl}]   "
            f"✅✅ {n_both_bull}   ↕ {n_mixed}   ❌❌ {n_both_bear}"
        )
        ctk.CTkLabel(summary, text=title_txt,
                     font=("Arial", 11, "bold"),
                     text_color="#e5e5ea").pack(side="left", padx=14, pady=10)

        # ── Column layout ─────────────────────────────────────────────────────
        # cols: 0=ETF  1=Sector  2=TF1 Status  3=TF1 Streak  4=TF1 Δ
        #                        5=TF2 Status  6=TF2 Streak  7=TF2 Δ
        # minsize fixes minimum pixel width per column; weight=1 on col 1 only
        # so Sector absorbs leftover space while all numeric cols stay fixed.
        _COL_MIN = (65, 140, 90, 68, 80, 90, 68, 80)
        _COL_WGT = (0,   1,  0,  0,  0,  0,  0,  0)
        NCOLS    = len(_COL_MIN)
        _PX      = (10, 6)   # (left_padx, right_padx) for every cell

        def _cfg_cols(frame: ctk.CTkFrame) -> None:
            for i, (mn, wt) in enumerate(zip(_COL_MIN, _COL_WGT)):
                frame.grid_columnconfigure(i, minsize=mn, weight=wt)

        # ── Single CTkScrollableFrame — header at row 0, data at rows 1+ ──────
        # Both header and data frames are children of the same scroll canvas,
        # so they share the same available width and the same minsize column
        # values → perfect alignment at every row.
        scroll = ctk.CTkScrollableFrame(container, fg_color=_DARK_BG,
                                        scrollbar_button_color="#3a3a3c",
                                        scrollbar_button_hover_color="#555555")
        scroll.pack(fill="both", expand=True)
        scroll.grid_columnconfigure(0, weight=1)

        # ── Header (row 0 inside scroll) ──────────────────────────────────────
        hdr = ctk.CTkFrame(scroll, fg_color="#252528", corner_radius=0)
        hdr.grid(row=0, column=0, sticky="ew", padx=0, pady=(0, 3))
        _cfg_cols(hdr)

        # Row 0: "ETF" + "Sector" (rowspan 2) + TF group labels (colspan 3 each)
        for col, txt in [(0, "ETF"), (1, "Sector")]:
            ctk.CTkLabel(hdr, text=txt, font=("Arial", 10, "bold"),
                         text_color="#999999", anchor="w").grid(
                row=0, column=col, rowspan=2,
                padx=_PX, pady=7, sticky="w")

        for grp_col, grp_lbl, grp_color in [
            (2, f"{tf1}  ·  MA({ma1})", "#e65100"),
            (5, f"{tf2}  ·  MA({ma2})", "#c84b00"),
        ]:
            ctk.CTkLabel(hdr, text=grp_lbl,
                         font=("Arial", 9, "bold"), text_color=grp_color,
                         anchor="w").grid(
                row=0, column=grp_col, columnspan=3,
                padx=_PX, pady=(6, 0), sticky="w")

        # Row 1: per-column sub-labels
        for col, (txt, color) in enumerate([
            ("Status", "#e65100"), ("Streak", "#e65100"), ("Δ vs MA", "#e65100"),
            ("Status", "#c84b00"), ("Streak", "#c84b00"), ("Δ vs MA", "#c84b00"),
        ], start=2):
            ctk.CTkLabel(hdr, text=txt, font=("Arial", 8),
                         text_color=color, anchor="w").grid(
                row=1, column=col, padx=_PX, pady=(0, 6), sticky="w")

        # ── Helpers ───────────────────────────────────────────────────────────
        _interval_unit = {"1d": "d", "1wk": "w", "1mo": "mo"}

        def _tf_cells(d: dict | None, interval: str) -> tuple:
            if d is None:
                return ("—", "—", "—", "#444444")
            above    = d.get("above", False)
            streak   = d.get("streak", 0)
            rs_ratio = d.get("rs_ratio", 0.0)
            rs_ma    = d.get("rs_ma", 1.0) or 1.0
            diff_pct = (rs_ratio / rs_ma - 1) * 100
            status   = "✅ Bull" if above else "❌ Bear"
            fg       = _ACCENT_G if above else _ACCENT_R
            unit     = _interval_unit.get(interval, "")
            return (status, f"{streak}{unit}", f"{diff_pct:+.2f}%", fg)

        def _row_bg(row: dict) -> str:
            d1 = row.get("tf1"); d2 = row.get("tf2")
            a1 = d1["above"] if d1 else None
            a2 = d2["above"] if d2 else None
            if a1 is True  and a2 is True:  return "#162816"
            if a1 is False and a2 is False: return "#281616"
            return "#1e1a10"

        # ── Data rows (start at row 1 inside scroll) ──────────────────────────
        for idx, row in enumerate(rows):
            ticker = row.get("ticker", "")
            sector = row.get("sector", "")
            bg     = _row_bg(row)
            s1, k1, d1, fg1 = _tf_cells(row.get("tf1"), tf1)
            s2, k2, d2, fg2 = _tf_cells(row.get("tf2"), tf2)

            rf = ctk.CTkFrame(scroll, fg_color=bg, corner_radius=0)
            rf.grid(row=idx + 1, column=0, sticky="ew", padx=0, pady=1)
            _cfg_cols(rf)

            for col, (val, color, fnt) in enumerate([
                (ticker, "#e5e5ea",  ("Arial", 11, "bold")),
                (sector, "#888888",  ("Arial", 10)),
                (s1,     fg1,        ("Arial", 11)),
                (k1,     fg1,        ("Arial", 11)),
                (d1,     fg1,        ("Arial", 11)),
                (s2,     fg2,        ("Arial", 11)),
                (k2,     fg2,        ("Arial", 11)),
                (d2,     fg2,        ("Arial", 11)),
            ]):
                ctk.CTkLabel(rf, text=val, font=fnt,
                             text_color=color, anchor="w").grid(
                    row=0, column=col, padx=_PX, pady=5, sticky="w")

    def _draw_strategy_breadth(self, result: object) -> None:
        """Render the index-wide Strategy Breadth result as a gauge + counts.

        *result* is the dict returned by run_index_strategy_breadth.
        """
        res: dict = result  # type: ignore[assignment]
        pct      = float(res.get("breadth_pct", 0.0))
        n_bull   = int(res.get("n_bull", 0))
        n_bear   = int(res.get("n_bear", 0))
        n_neut   = int(res.get("n_neutral", 0))
        n_err    = int(res.get("n_error", 0))
        index_nm = res.get("index", "Index")
        strat_nm = res.get("strategy", "")
        tf       = res.get("tf", "")

        # Participation context (with fallbacks for older result dicts).
        n_decided = int(res.get("n_decided", n_bull + n_bear))
        scanned   = int(res.get("scanned", n_bull + n_bear + n_neut + n_err))
        total     = int(res.get("total", scanned))

        bar_color = _ACCENT_G if pct >= 0 else _ACCENT_R

        # Split the chart area: matplotlib gauge/counts on top, an entries table
        # (last entry per symbol) below. The container is destroyed wholesale on
        # the next _render so no widgets leak across loads.
        self._sb_container = ctk.CTkFrame(self._chart_frame, fg_color=_DARK_BG,
                                          corner_radius=0)
        self._sb_container.pack(fill="both", expand=True)

        top_frame = ctk.CTkFrame(self._sb_container, fg_color=_DARK_BG,
                                 corner_radius=0)
        top_frame.pack(fill="both", expand=True)

        fig, (ax_g, ax_c) = plt.subplots(
            2, 1, figsize=(9, 4),
            gridspec_kw={"height_ratios": [1.1, 1.0]},
        )
        self._apply_chart_theme(fig, [ax_g, ax_c])

        # ── Top: diverging gauge on a -100…+100 axis ──────────────────────────
        ax_g.barh([0], [pct], color=bar_color, height=0.5,
                  edgecolor=_DARK_TEXT, linewidth=0.6)
        ax_g.axvline(0, color=_DARK_TEXT, linewidth=1.0)
        ax_g.set_xlim(-100, 100)
        ax_g.set_ylim(-1, 1)
        ax_g.set_yticks([])
        ax_g.set_xticks([-100, -50, 0, 50, 100])
        ax_g.set_xticklabels(["-100\nBEAR", "-50", "0", "50", "100\nBULL"])
        ax_g.grid(axis="y", visible=False)
        ax_g.set_title(
            f"Strategy Breadth — {strat_nm} · {index_nm} · TF {tf}",
            color=_DARK_TEXT, fontsize=11)
        if n_decided:
            ax_g.text(0, 0.62, f"{pct:+.1f}%", ha="center", va="bottom",
                      color=bar_color, fontsize=26, fontweight="bold",
                      transform=ax_g.get_xaxis_transform())
        else:
            ax_g.text(0, 0.62, "no signal", ha="center", va="bottom",
                      color="#8e8e93", fontsize=20, fontweight="bold",
                      transform=ax_g.get_xaxis_transform())

        # Basis line: breadth is over DECIDED symbols only — state how many that
        # is, and flag partial/low-coverage scans prominently (red) so the
        # headline number is never read as if it covered the whole universe.
        is_partial   = scanned < total
        err_fraction = (n_err / total) if total else 0.0
        low_coverage = err_fraction > 0.25 or n_decided == 0
        basis = f"based on {n_decided} decided of {scanned} scanned"
        if is_partial:
            basis = f"⚠ PARTIAL — only {scanned}/{total} scanned · " + basis
        elif low_coverage:
            basis = f"⚠ {n_err}/{total} no-data · " + basis
        ax_g.text(0, 0.16, basis, ha="center", va="bottom",
                  color=(_ACCENT_R if (is_partial or low_coverage) else "#8e8e93"),
                  fontsize=9, fontweight="bold" if (is_partial or low_coverage) else "normal",
                  transform=ax_g.get_xaxis_transform())

        # ── Bottom: Bull / Neutral / Bear counts (neutral shown, not hidden) ───
        cats   = ["Bull", "Neutral", "Bear"]
        vals   = [n_bull, n_neut, n_bear]
        colors = [_ACCENT_G, "#8e8e93", _ACCENT_R]
        bars   = ax_c.bar(cats, vals, color=colors, alpha=0.85, width=0.55)
        ax_c.set_ylabel("Symbols", color=_DARK_TEXT, fontsize=9)
        top = max(vals) if any(vals) else 1
        ax_c.set_ylim(0, top * 1.18)
        for rect, v in zip(bars, vals):
            ax_c.text(rect.get_x() + rect.get_width() / 2, v + top * 0.02,
                      str(v), ha="center", va="bottom",
                      color=_DARK_TEXT, fontsize=11, fontweight="bold")

        sub = (f"{n_decided} decided ({n_bull}↑ {n_bear}↓)  ·  "
               f"{n_neut} neutral  ·  {n_err} no-data")
        ax_c.set_title(sub, color="#8e8e93", fontsize=9)

        fig.tight_layout(pad=1.4)
        self._embed_figure(fig, master=top_frame)

        # ── Entries table (last entry per symbol) ─────────────────────────────
        self._build_entries_table(self._sb_container, res.get("per_symbol", []))

    def _build_entries_table(self, parent: object, per_symbol: list) -> None:
        """Render a scrollable 'last entry per symbol' table below the gauge.

        Only symbols that actually fired an entry within the lookback window are
        listed (rows with no entry are omitted), sorted most-recent-entry first.
        """
        _COL_W = (90, 70, 150, 80, 100, 70)
        _HEADERS = ("Symbol", "Dir", "Last Entry", "Bars Ago", "Price", "MTF")

        # Keep only symbols with a real entry; most recent first.
        shown = sorted(
            [r for r in per_symbol if r.get("bars_ago") is not None],
            key=lambda r: r["bars_ago"],
        )

        wrapper = ctk.CTkFrame(parent, fg_color="#161618", corner_radius=0,
                               height=220)
        wrapper.pack(fill="both", expand=False, side="bottom")
        wrapper.pack_propagate(False)

        title = f"Last entry per symbol  ·  {len(shown)} with an entry"
        ctk.CTkLabel(wrapper, text=title, font=("Arial", 10, "bold"),
                     text_color="#8e8e93").pack(anchor="w", padx=10, pady=(6, 2))

        table = ctk.CTkScrollableFrame(wrapper, fg_color="#161618",
                                       corner_radius=0)
        table.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        for c, w in enumerate(_COL_W):
            table.grid_columnconfigure(c, minsize=w, weight=0)

        # Header row
        for c, head in enumerate(_HEADERS):
            ctk.CTkLabel(table, text=head, font=("Arial", 10, "bold"),
                         text_color="#aaaaaa", anchor="w").grid(
                row=0, column=c, padx=6, pady=(2, 4), sticky="w")

        if not shown:
            ctk.CTkLabel(table, text="No entries found in the lookback window.",
                         font=("Arial", 10), text_color="#8e8e93").grid(
                row=1, column=0, columnspan=len(_HEADERS),
                padx=6, pady=8, sticky="w")
            return

        for i, r in enumerate(shown, start=1):
            direction = r.get("last_entry_dir", "") or "—"
            dir_color = (_ACCENT_G if direction == "BULL"
                         else _ACCENT_R if direction == "BEAR" else "#8e8e93")
            ba = r.get("bars_ago")
            cells = (
                (r.get("symbol", ""),                       _DARK_TEXT),
                (direction,                                 dir_color),
                (r.get("last_entry_date", "") or "—",       _DARK_TEXT),
                ("—" if ba is None else str(ba),            _DARK_TEXT),
                ("—" if not r.get("last_entry_price") else f'{r["last_entry_price"]:g}', _DARK_TEXT),
                (f'{r.get("mtf", 0.0):g}',                  _DARK_TEXT),
            )
            for c, (txt, color) in enumerate(cells):
                ctk.CTkLabel(table, text=str(txt), font=("Arial", 10),
                             text_color=color, anchor="w").grid(
                    row=i, column=c, padx=6, pady=1, sticky="w")

    def _embed_figure(self, fig: Figure, master: Optional[object] = None) -> None:
        """Attach a matplotlib figure to *master* (defaults to the chart frame)."""
        self._figure = fig
        self._canvas = FigureCanvasTkAgg(fig, master=master or self._chart_frame)
        self._canvas.draw()
        self._canvas.get_tk_widget().pack(fill="both", expand=True)

    def _apply_chart_theme(self, fig: Figure, axes: list) -> None:
        """Apply dark theme consistent with the CustomTkinter dark palette."""
        fig.patch.set_facecolor(_DARK_BG)
        for ax in axes:
            ax.set_facecolor(_DARK_AX)
            ax.tick_params(colors=_DARK_TEXT, labelsize=8)
            ax.spines["bottom"].set_color(_DARK_GRID)
            ax.spines["top"].set_color(_DARK_GRID)
            ax.spines["left"].set_color(_DARK_GRID)
            ax.spines["right"].set_color(_DARK_GRID)
            ax.grid(color=_DARK_GRID, linewidth=0.5, linestyle="--", alpha=0.5)
            ax.yaxis.label.set_color(_DARK_TEXT)
            ax.xaxis.label.set_color(_DARK_TEXT)

    # ── Dashboard update ───────────────────────────────────────────────────────

    def _update_dashboard(self, snapshot: dict) -> None:
        """Update all six dashboard metric labels from a snapshot dict."""
        def _fmt(key: str, val: float) -> tuple[str, str]:
            text = f"{val:,.2f}"
            if key in ("ad_line", "mcclellan_osc", "summation_index", "nhnl_index"):
                color = _ACCENT_G if val > 0 else _ACCENT_R
            elif key == "upvol_pct":
                color = _ACCENT_G if val > 50 else _ACCENT_R
            else:
                color = _DARK_TEXT
            return text, color

        for key, lbl in self._dash_values.items():
            val = snapshot.get(key, 0.0)
            text, color = _fmt(key, val)
            lbl.configure(text=text, text_color=color)

    # ── Error display ──────────────────────────────────────────────────────────

    def _show_error(self, msg: str) -> None:
        """Show an error message in the error label; auto-hide after 5 seconds."""
        self._error_lbl.configure(text=msg)
        self._error_lbl.grid()
        self.after(5000, self._hide_error)

    def _hide_error(self) -> None:
        """Hide the error label."""
        try:
            self._error_lbl.grid_remove()
        except Exception:
            pass
