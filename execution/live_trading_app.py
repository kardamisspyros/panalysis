"""
live_trading_app.py
===================
Live Trading mode — extends QuantBotApp so the full Analysis Studio
(strategy builder, backtest, ML, charts) is available in the same window.

New in this version
-------------------
- Autonomous Strategy Selectors: CTkOptionMenu for Entry Strategy (loaded
  strategy files) and Exit Mode, snapshotted safely before worker threads.
- Perpetuals Risk & Context Panel: Liquidation Price with 5% proximity alert,
  Dynamic Margin Health progress bar (green/yellow/red), Funding Rate + next
  settlement countdown.
- Upgraded Order Monitor: full lifecycle columns (PENDING→SUBMITTED→OPEN→FILLED)
  with TP/SL trigger prices, per-status colour coding.
- Signal routing: engine.on_signal EngineResult pushed to exec log via after(0).
  Rejected trades show a high-visibility [REJECTED] banner.
- Thread-safe push API: push_signal_result(), push_perp_risk(), push_funding_info()
  for engine.py / external callers.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import customtkinter as ctk
import tkinter.ttk as ttk

from app_paths import STRATEGIES_DIR

# Same palette as Analysis Studio (ui_builder.py)
_BG0  = "#f0f0f0"
_BG1  = "#ffffff"
_BG2  = "#f7f7f7"
_BG3  = "#e5e5e5"
_T1   = "#111111"
_T2   = "#444444"
_T3   = "#888888"
_GRN  = "#28a745"
_GRN2 = "#2e7d32"
_RED  = "#dc3545"
_RED2 = "#c62828"
_YLW  = "#e67e22"
_YLW2 = "#f39c12"
_BLU  = "#1565c0"

_REFRESH_MS   = 5_000
_LIQ_WARN_PCT = 0.05   # liq within 5% of mark → aggressive highlight

logger = logging.getLogger("QuantBot.LiveTrading")


# ── Log handler ────────────────────────────────────────────────────────────────

class _ExecLogHandler(logging.Handler):
    """Appends execution-module log records to a CTkTextbox."""

    _FMT = logging.Formatter(
        "%(asctime)s [%(levelname)-5s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    def __init__(self, widget: ctk.CTkTextbox) -> None:
        super().__init__()
        self._widget = widget
        self.setFormatter(self._FMT)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record) + "\n"
            tag = {
                logging.DEBUG:    "dim",
                logging.INFO:     "info",
                logging.WARNING:  "warn",
                logging.ERROR:    "err",
                logging.CRITICAL: "err",
            }.get(record.levelno, "info")
            self._widget.after(0, self._insert, msg, tag)
        except Exception:
            pass

    def _insert(self, msg: str, tag: str) -> None:
        try:
            self._widget.configure(state="normal")
            self._widget._textbox.insert("end", msg, tag)
            self._widget._textbox.see("end")
            self._widget.configure(state="disabled")
        except Exception:
            pass


# ── Live Trading App ───────────────────────────────────────────────────────────

class LiveTradingApp:
    """
    Mixin that extends QuantBotApp with live execution capabilities.

    Usage (from main.py)
    --------------------
        from live_trading_app import LiveTradingApp
        app = LiveTradingApp()
        app.mainloop()
    """

    def __new__(cls):
        from main import QuantBotApp

        class _LiveApp(QuantBotApp):
            """QuantBotApp + Live Trading tab."""

            def __init__(self_inner):
                # ── Trading state (set BEFORE super().__init__) ───────────────
                self_inner._exec_engine   = None
                self_inner._trade_client  = None
                self_inner._trade_store   = None
                self_inner._connected     = False
                self_inner._trading_en    = False
                self_inner._testnet       = False
                self_inner._paper_mode    = False
                self_inner._t_refresh_id: Optional[int] = None
                self_inner._exec_log_handler: Optional[_ExecLogHandler] = None

                # Execution config
                self_inner._live_trade_config: dict = {
                    "sl_pct":        1.0,
                    "tp_pct":        2.0,
                    "leverage":      1.0,
                    "sizing_mode":   "risk_pct",
                    "sizing_amount": 1.0,
                    "max_positions": 3,
                    "daily_loss_pct": 5.0,
                    "allow_reverse": False,
                    "paper_balance": 10_000.0,
                }

                # Data cache (all guarded by _data_lock)
                self_inner._data_lock            = threading.Lock()
                self_inner._t_balance:           Optional[float]    = None
                self_inner._t_daily_pnl:         Optional[float]    = None
                self_inner._t_positions:         list               = []
                self_inner._t_orders:            list[dict]         = []
                self_inner._t_last_refresh:      Optional[datetime] = None
                # Perp-specific
                self_inner._t_liq_price:         Optional[float]    = None
                self_inner._t_mark_price:        Optional[float]    = None
                self_inner._t_margin_ratio:      Optional[float]    = None
                self_inner._t_funding_rate:      Optional[float]    = None
                self_inner._t_funding_next_ts:   Optional[int]      = None
                self_inner._t_funding_symbol:    str                = ""
                # Session stats (accumulated during this app session)
                self_inner._session_trades:      list               = []
                # Signal status widget registry {asset: (frame, sig_lbl, score_lbl, time_lbl)}
                self_inner._signal_widgets:      dict               = {}
                # Trade notes keyed by "symbol_time"
                self_inner._trade_notes:         dict               = {}
                # Trailing SL active set + high-water-mark per symbol
                self_inner._trailing_sl_syms:    set                = set()
                self_inner._trail_sl_hwm:        dict               = {}

                # Build full Analysis Studio UI
                super().__init__()

                # Extend with trading UI
                self_inner.title("No-Code Quant Bot v3.6 — Live Trading")
                self_inner._add_trading_sidebar()
                self_inner._add_trading_tab()
                self_inner._schedule_t_refresh()

            # ── Sidebar ───────────────────────────────────────────────────────

            def _add_trading_sidebar(self_inner):
                sb = self_inner.sidebar

                ctk.CTkFrame(sb, height=1, fg_color=_BG3).pack(
                    fill="x", padx=8, pady=(8, 4))
                ctk.CTkLabel(sb, text="🔴 TRADING",
                             font=("Arial", 8, "bold"), text_color=_T3
                             ).pack(pady=(2, 4), padx=8)

                self_inner._t_net_lbl = ctk.CTkLabel(
                    sb, text="● MAINNET",
                    font=("Arial", 9, "bold"), text_color=_RED)
                self_inner._t_net_lbl.pack(padx=8, pady=(0, 2))

                self_inner._t_net_switch = ctk.CTkSegmentedButton(
                    sb, values=["Main", "Paper"],
                    width=100, height=26,
                    selected_color=_GRN, selected_hover_color=_GRN2,
                    unselected_color=_BG3, unselected_hover_color="#d5d5d5",
                    text_color=_T1, font=("Arial", 9),
                    command=self_inner._on_t_net_change,
                )
                self_inner._t_net_switch.set("Main")
                self_inner._t_net_switch.pack(padx=8, pady=(0, 4))

                self_inner._t_connect_btn = ctk.CTkButton(
                    sb, text="Connect",
                    width=92, height=30, corner_radius=5,
                    fg_color=_GRN, hover_color=_GRN2,
                    text_color="#ffffff", font=("Arial", 9, "bold"),
                    command=self_inner._toggle_connect,
                )
                self_inner._t_connect_btn.pack(padx=8, pady=2)

                self_inner._t_enable_btn = ctk.CTkButton(
                    sb, text="Enable",
                    width=92, height=30, corner_radius=5,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 9, "bold"),
                    command=self_inner._toggle_trading,
                    state="disabled",
                )
                self_inner._t_enable_btn.pack(padx=8, pady=2)

                ctk.CTkButton(
                    sb, text="⚠ Kill",
                    width=92, height=28, corner_radius=5,
                    fg_color=_RED, hover_color=_RED2,
                    text_color="#ffffff", font=("Arial", 9, "bold"),
                    command=self_inner._kill_switch,
                ).pack(padx=8, pady=(2, 4))

                self_inner._t_refresh_lbl = ctk.CTkLabel(
                    sb, text="refresh: —",
                    font=("Arial", 8), text_color=_T3)
                self_inner._t_refresh_lbl.pack(padx=8, pady=(0, 6))

                tab_key = "🔴 Trading"
                b = ctk.CTkButton(
                    self_inner.sidebar, text="🔴\nTrading",
                    width=92, height=56, corner_radius=6,
                    fg_color="transparent", hover_color=_BG3,
                    text_color=_T2, font=("Arial", 9),
                    command=lambda: self_inner._nav_to(tab_key))
                b.pack(pady=2, padx=8)
                self_inner._nav_btns[tab_key] = b

            # ── Trading tab ───────────────────────────────────────────────────

            def _add_trading_tab(self_inner):
                import tkinter as _tk
                tv = self_inner.tabview
                self_inner.tab_trading = tv.add("🔴 Trading")
                tab = self_inner.tab_trading

                tab.grid_rowconfigure(0, weight=0)   # stat bar (always visible)
                tab.grid_rowconfigure(1, weight=1)   # sub-tabview
                tab.grid_columnconfigure(0, weight=1)

                # ── Row 0: Stat bar (8 cards) ─────────────────────────────────
                stat = ctk.CTkFrame(tab, fg_color=_BG2, corner_radius=6)
                stat.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
                for _i in range(8):
                    stat.grid_columnconfigure(_i, weight=1)

                def _stat(col, title):
                    f = ctk.CTkFrame(stat, fg_color=_BG3, corner_radius=6)
                    f.grid(row=0, column=col, padx=6, pady=6, sticky="ew")
                    ctk.CTkLabel(f, text=title,
                                 font=("Arial", 9), text_color=_T3).pack(pady=(6, 1))
                    lbl = ctk.CTkLabel(f, text="—",
                                       font=("Arial", 16, "bold"), text_color=_T1)
                    lbl.pack(pady=(0, 6))
                    return lbl

                self_inner._st_balance      = _stat(0, "Balance (USDT)")
                self_inner._st_pnl          = _stat(1, "Daily P&L")
                self_inner._st_positions    = _stat(2, "Open Positions")
                self_inner._st_orders       = _stat(3, "Orders (today)")
                self_inner._st_sess_trades  = _stat(4, "Sess. Trades")
                self_inner._st_sess_winrate = _stat(5, "Win Rate")
                self_inner._st_sess_pnl     = _stat(6, "Sess. PnL")
                self_inner._st_atr          = _stat(7, "ATR(14) TF1")

                # ── Row 1: Sub-tab view ───────────────────────────────────────
                sub_tv = ctk.CTkTabview(
                    tab,
                    fg_color=_BG2,
                    segmented_button_fg_color=_BG3,
                    segmented_button_selected_color=_BLU,
                    segmented_button_selected_hover_color="#0d47a1",
                    segmented_button_unselected_color=_BG3,
                    segmented_button_unselected_hover_color="#d5d5d5",
                    text_color=_T1,
                )
                sub_tv.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 8))

                tab_pos  = sub_tv.add("📍  Positions")
                tab_dash = sub_tv.add("📊  Dashboard")
                tab_cfg  = sub_tv.add("⚙️  Config")

                # ════════════════════════════════════════════════════════════════
                # Sub-tab 1 — "📍 Positions": Trade panel + Tables + Exec Log
                # ════════════════════════════════════════════════════════════════
                tab_pos.grid_rowconfigure(0, weight=0)   # manual trade + calc
                tab_pos.grid_rowconfigure(1, weight=1)   # tables
                tab_pos.grid_rowconfigure(2, weight=1)   # exec log
                tab_pos.grid_columnconfigure(0, weight=1)

                # ── Manual Trade + Calculator row ─────────────────────────────
                trade_row = ctk.CTkFrame(tab_pos, fg_color="transparent")
                trade_row.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 4))
                trade_row.grid_columnconfigure(0, weight=1)
                trade_row.grid_columnconfigure(1, weight=1)

                # Manual Trade Panel
                manual_frame = ctk.CTkFrame(trade_row, fg_color=_BG2, corner_radius=8)
                manual_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

                mt_hdr = ctk.CTkFrame(manual_frame, fg_color=_BG3,
                                      corner_radius=6, height=26)
                mt_hdr.pack(fill="x", padx=6, pady=(6, 4))
                mt_hdr.pack_propagate(False)
                ctk.CTkLabel(mt_hdr, text="✋  Manual Trade",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)

                mt_row1 = ctk.CTkFrame(manual_frame, fg_color="transparent")
                mt_row1.pack(fill="x", padx=8, pady=(0, 4))

                ctk.CTkLabel(mt_row1, text="Asset:", font=("Arial", 9),
                             text_color=_T3).pack(side="left", padx=(0, 2))
                self_inner._mt_asset_entry = ctk.CTkEntry(
                    mt_row1, width=92, height=26,
                    fg_color=_BG1, border_color=_BG3,
                    text_color=_T1, font=("Arial", 10),
                    placeholder_text="BTCUSDT")
                self_inner._mt_asset_entry.pack(side="left", padx=(0, 6))

                ctk.CTkLabel(mt_row1, text="Side:", font=("Arial", 9),
                             text_color=_T3).pack(side="left", padx=(0, 2))
                self_inner._mt_side_btn = ctk.CTkSegmentedButton(
                    mt_row1, values=["BUY", "SELL"],
                    width=100, height=26,
                    selected_color=_GRN, selected_hover_color=_GRN2,
                    unselected_color=_BG3, unselected_hover_color="#d5d5d5",
                    text_color=_T1, font=("Arial", 9),
                    command=self_inner._on_mt_side_changed,
                )
                self_inner._mt_side_btn.set("BUY")
                self_inner._mt_side_btn.pack(side="left", padx=(0, 6))

                ctk.CTkLabel(mt_row1, text="Type:", font=("Arial", 9),
                             text_color=_T3).pack(side="left", padx=(0, 2))
                self_inner._mt_order_type = ctk.CTkOptionMenu(
                    mt_row1, values=["Market", "Limit"],
                    width=80, height=26,
                    fg_color=_BG3, button_color=_BG3,
                    button_hover_color="#d5d5d5",
                    text_color=_T1, dropdown_fg_color=_BG1,
                    dropdown_hover_color=_BG3, dropdown_text_color=_T1,
                    font=("Arial", 9))
                self_inner._mt_order_type.pack(side="left")

                mt_row2 = ctk.CTkFrame(manual_frame, fg_color="transparent")
                mt_row2.pack(fill="x", padx=8, pady=(0, 4))

                def _mtl(p, t):
                    ctk.CTkLabel(p, text=t, font=("Arial", 9),
                                 text_color=_T3).pack(side="left", padx=(0, 2))

                def _mte(p, w=58, ph=""):
                    e = ctk.CTkEntry(p, width=w, height=26,
                                     fg_color=_BG1, border_color=_BG3,
                                     text_color=_T1, font=("Arial", 10),
                                     placeholder_text=ph)
                    e.pack(side="left", padx=(0, 6))
                    return e

                _mtl(mt_row2, "Lev×")
                self_inner._mt_lev_entry = _mte(mt_row2, 48, "1")
                _mtl(mt_row2, "TP%")
                self_inner._mt_tp_entry  = _mte(mt_row2, 52, "2.0")
                _mtl(mt_row2, "SL%")
                self_inner._mt_sl_entry  = _mte(mt_row2, 52, "1.0")
                _mtl(mt_row2, "Qty")
                self_inner._mt_qty_entry = _mte(mt_row2, 70, "auto")

                mt_row3 = ctk.CTkFrame(manual_frame, fg_color="transparent")
                mt_row3.pack(fill="x", padx=8, pady=(0, 6))
                self_inner._mt_open_btn = ctk.CTkButton(
                    mt_row3, text="⚡ Open Now",
                    width=110, height=30, corner_radius=5,
                    fg_color=_GRN, hover_color=_GRN2,
                    text_color="#ffffff", font=("Arial", 10, "bold"),
                    command=self_inner._open_manual_trade)
                self_inner._mt_open_btn.pack(side="left")
                self_inner._mt_status_lbl = ctk.CTkLabel(
                    mt_row3, text="", font=("Arial", 9), text_color=_T3)
                self_inner._mt_status_lbl.pack(side="left", padx=8)

                for _e in (self_inner._mt_lev_entry, self_inner._mt_tp_entry,
                           self_inner._mt_sl_entry, self_inner._mt_qty_entry):
                    _e.bind("<KeyRelease>",
                            lambda _evt: self_inner._recalc_trade())

                # Pre-Trade Calculator
                calc_frame = ctk.CTkFrame(trade_row, fg_color=_BG2, corner_radius=8)
                calc_frame.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

                calc_hdr = ctk.CTkFrame(calc_frame, fg_color=_BG3,
                                        corner_radius=6, height=26)
                calc_hdr.pack(fill="x", padx=6, pady=(6, 4))
                calc_hdr.pack_propagate(False)
                ctk.CTkLabel(calc_hdr, text="🧮  Pre-Trade Calculator",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)
                ctk.CTkButton(calc_hdr, text="↻ Calc", width=60, height=22,
                              corner_radius=4,
                              fg_color=_BG3, hover_color="#d5d5d5",
                              text_color=_T2, font=("Arial", 9),
                              command=self_inner._recalc_trade
                              ).pack(side="right", padx=6, pady=2)

                calc_body = ctk.CTkFrame(calc_frame, fg_color="transparent")
                calc_body.pack(fill="both", padx=8, pady=(0, 4), expand=True)
                for _ci in range(4):
                    calc_body.grid_columnconfigure(_ci, weight=1)

                def _calc_card(col, label):
                    f = ctk.CTkFrame(calc_body, fg_color=_BG3, corner_radius=6)
                    f.grid(row=0, column=col, padx=3, pady=2, sticky="ew")
                    ctk.CTkLabel(f, text=label, font=("Arial", 8),
                                 text_color=_T3).pack(pady=(5, 1))
                    lbl = ctk.CTkLabel(f, text="—",
                                       font=("Arial", 11, "bold"), text_color=_T1)
                    lbl.pack(pady=(0, 5))
                    return lbl

                self_inner._calc_qty_lbl    = _calc_card(0, "Qty")
                self_inner._calc_margin_lbl = _calc_card(1, "Margin (USDT)")
                self_inner._calc_risk_lbl   = _calc_card(2, "Risk (USDT)")
                self_inner._calc_rr_lbl     = _calc_card(3, "R:R Ratio")

                self_inner._calc_detail_lbl = ctk.CTkLabel(
                    calc_frame,
                    text="Fill in Lev×, TP%, SL% above then press ↻ Calc",
                    font=("Arial", 8), text_color=_T3)
                self_inner._calc_detail_lbl.pack(padx=8, pady=(0, 6), anchor="w")

                # ── Tables (Positions + Orders) ───────────────────────────────
                tables = ctk.CTkFrame(tab_pos, fg_color="transparent")
                tables.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
                tables.grid_rowconfigure(1, weight=1)
                tables.grid_columnconfigure((0, 1), weight=1)

                _pos_title_row = ctk.CTkFrame(tables, fg_color="transparent")
                _pos_title_row.grid(row=0, column=0, sticky="ew",
                                    padx=4, pady=(4, 2))
                _pos_title_row.grid_columnconfigure(0, weight=1)
                ctk.CTkLabel(_pos_title_row, text="📍  Open Positions",
                             font=("Arial", 11, "bold"), text_color=_GRN
                             ).grid(row=0, column=0, sticky="w")
                _pbr = ctk.CTkFrame(_pos_title_row, fg_color="transparent")
                _pbr.grid(row=0, column=1, sticky="e")

                self_inner._t_close_pos_btn = ctk.CTkButton(
                    _pbr, text="🔴 Close",
                    width=68, height=24, corner_radius=5,
                    fg_color=_RED, hover_color=_RED2,
                    text_color="#ffffff", font=("Arial", 9, "bold"),
                    command=self_inner._close_t_position)
                self_inner._t_close_pos_btn.pack(side="left", padx=(0, 3))

                ctk.CTkButton(
                    _pbr, text="BE SL",
                    width=52, height=24, corner_radius=5,
                    fg_color=_YLW, hover_color=_YLW2,
                    text_color="#ffffff", font=("Arial", 9, "bold"),
                    command=self_inner._set_breakeven_sl,
                ).pack(side="left", padx=(0, 3))

                self_inner._trail_sl_btn = ctk.CTkButton(
                    _pbr, text="Trail SL",
                    width=60, height=24, corner_radius=5,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 9),
                    command=self_inner._toggle_trailing_sl)
                self_inner._trail_sl_btn.pack(side="left", padx=(0, 3))

                ctk.CTkButton(
                    _pbr, text="+ Add",
                    width=50, height=24, corner_radius=5,
                    fg_color=_BLU, hover_color="#0d47a1",
                    text_color="#ffffff", font=("Arial", 9, "bold"),
                    command=self_inner._scale_in,
                ).pack(side="left", padx=(0, 3))

                ctk.CTkButton(
                    _pbr, text="½ Out",
                    width=50, height=24, corner_radius=5,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 9, "bold"),
                    command=self_inner._scale_out,
                ).pack(side="left")

                _pf = ctk.CTkFrame(tables, fg_color=_BG2, corner_radius=6)
                _pf.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
                _pf.grid_rowconfigure(0, weight=1)
                _pf.grid_columnconfigure(0, weight=1)

                pos_cols = ("Symbol", "Side", "Size", "Entry",
                            "Unrl PnL", "Lev", "TP", "SL", "Liq")
                self_inner._t_pos_tree = ttk.Treeview(
                    _pf, columns=pos_cols, show="headings",
                    style="Dark.Treeview", selectmode="browse")
                for col, w in zip(pos_cols, (80, 50, 60, 80, 75, 45, 75, 75, 80)):
                    self_inner._t_pos_tree.heading(col, text=col)
                    self_inner._t_pos_tree.column(col, width=w,
                                                  anchor="w", minwidth=36)
                self_inner._t_pos_tree.tag_configure("profit",   background="#e8f5e9")
                self_inner._t_pos_tree.tag_configure("loss",     background="#ffebee")
                self_inner._t_pos_tree.tag_configure("liq_warn", background="#fff3e0")
                self_inner._t_pos_tree.tag_configure("trailing", background="#e3f2fd")
                self_inner._t_pos_tree.tag_configure("neutral",  background="#f5f5f5")
                _pos_sb = ttk.Scrollbar(_pf, orient="vertical",
                                        command=self_inner._t_pos_tree.yview)
                self_inner._t_pos_tree.configure(yscrollcommand=_pos_sb.set)
                _pos_sb.grid(row=0, column=1, sticky="ns")
                self_inner._t_pos_tree.grid(row=0, column=0, sticky="nsew",
                                            padx=2, pady=2)

                _ord_title_row = ctk.CTkFrame(tables, fg_color="transparent")
                _ord_title_row.grid(row=0, column=1, sticky="ew",
                                    padx=4, pady=(4, 2))
                _ord_title_row.grid_columnconfigure(0, weight=1)
                ctk.CTkLabel(_ord_title_row, text="📋  Order Lifecycle",
                             font=("Arial", 11, "bold"), text_color=_T2
                             ).grid(row=0, column=0, sticky="w")
                ctk.CTkButton(
                    _ord_title_row, text="📝 Note",
                    width=64, height=24, corner_radius=5,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 9),
                    command=self_inner._add_trade_note,
                ).grid(row=0, column=1, sticky="e", padx=(6, 0))

                _of = ctk.CTkFrame(tables, fg_color=_BG2, corner_radius=6)
                _of.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
                _of.grid_rowconfigure(0, weight=1)
                _of.grid_columnconfigure(0, weight=1)

                ord_cols = ("Symbol", "Side", "Type", "Qty",
                            "TP", "SL", "Status", "Time", "Note")
                self_inner._t_ord_tree = ttk.Treeview(
                    _of, columns=ord_cols, show="headings",
                    style="Dark.Treeview", selectmode="browse")
                for col, w in zip(ord_cols, (75, 45, 60, 55, 65, 65, 90, 68, 88)):
                    self_inner._t_ord_tree.heading(col, text=col)
                    self_inner._t_ord_tree.column(col, width=w,
                                                  anchor="w", minwidth=30)
                self_inner._t_ord_tree.tag_configure("pending",   background="#fafafa")
                self_inner._t_ord_tree.tag_configure("submitted", background="#fff8e1")
                self_inner._t_ord_tree.tag_configure("open",      background="#e8f5e9")
                self_inner._t_ord_tree.tag_configure("filled",    background="#e3f2fd")
                self_inner._t_ord_tree.tag_configure("error",     background="#ffebee")
                self_inner._t_ord_tree.tag_configure("neutral",   background="#f5f5f5")
                _ord_sb = ttk.Scrollbar(_of, orient="vertical",
                                        command=self_inner._t_ord_tree.yview)
                self_inner._t_ord_tree.configure(yscrollcommand=_ord_sb.set)
                _ord_sb.grid(row=0, column=1, sticky="ns")
                self_inner._t_ord_tree.grid(row=0, column=0, sticky="nsew",
                                            padx=2, pady=2)

                # ── Execution Log ─────────────────────────────────────────────
                log_hdr = ctk.CTkFrame(tab_pos, fg_color=_BG2, corner_radius=6)
                log_hdr.grid(row=2, column=0, sticky="nsew", padx=4, pady=(0, 4))
                log_hdr.grid_rowconfigure(1, weight=1)
                log_hdr.grid_columnconfigure(0, weight=1)

                log_title = ctk.CTkFrame(log_hdr, fg_color=_BG3,
                                         corner_radius=6, height=28)
                log_title.grid(row=0, column=0, sticky="ew",
                               padx=6, pady=(6, 2))
                log_title.grid_propagate(False)
                ctk.CTkLabel(log_title, text="⚡  Execution Log",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)
                ctk.CTkButton(log_title, text="Clear", width=55, height=22,
                              fg_color=_BG3, hover_color="#d5d5d5",
                              text_color=_T3, font=("Arial", 9), corner_radius=4,
                              command=self_inner._clear_exec_log
                              ).pack(side="right", padx=6, pady=3)

                self_inner._exec_log = ctk.CTkTextbox(
                    log_hdr,
                    font=("Courier New", 10),
                    fg_color="#fafafa",
                    text_color=_T2,
                    state="disabled",
                )
                self_inner._exec_log.grid(row=1, column=0, sticky="nsew",
                                          padx=6, pady=(0, 6))

                _tb = self_inner._exec_log._textbox
                _tb.tag_configure("info",     foreground=_T3)
                _tb.tag_configure("warn",     foreground=_YLW)
                _tb.tag_configure("err",      foreground=_RED)
                _tb.tag_configure("dim",      foreground="#bbbbbb")
                _tb.tag_configure("opened",   foreground=_GRN)
                _tb.tag_configure("reversed", foreground=_YLW2)
                _tb.tag_configure("rejected", foreground=_RED)
                _tb.tag_configure("pending_", foreground="#9e9e9e")

                self_inner._exec_log_handler = _ExecLogHandler(self_inner._exec_log)
                self_inner._exec_log_handler.setLevel(logging.DEBUG)
                for _nm in ("bybit_client", "execution_engine", "signal_consumer",
                            "order_manager", "risk_manager", "live_bridge",
                            "state_store", "QuantBot.LiveTrading"):
                    logging.getLogger(_nm).addHandler(self_inner._exec_log_handler)

                # ════════════════════════════════════════════════════════════════
                # Sub-tab 2 — "📊 Dashboard": Signals + Risk + Session
                # ════════════════════════════════════════════════════════════════
                tab_dash.grid_rowconfigure(0, weight=0)   # signal status
                tab_dash.grid_rowconfigure(1, weight=0)   # perp risk + risk exposure
                tab_dash.grid_rowconfigure(2, weight=1)   # session dashboard
                tab_dash.grid_columnconfigure(0, weight=1)

                # ── Signal Status Panel ────────────────────────────────────────
                sig_outer = ctk.CTkFrame(tab_dash, fg_color=_BG2, corner_radius=8)
                sig_outer.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 4))

                sig_hdr = ctk.CTkFrame(sig_outer, fg_color=_BG3,
                                       corner_radius=6, height=26)
                sig_hdr.pack(fill="x", padx=6, pady=(6, 2))
                sig_hdr.pack_propagate(False)
                ctk.CTkLabel(sig_hdr, text="📡  Signal Status",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)
                ctk.CTkLabel(sig_hdr, text="live feed — updates on each scan",
                             font=("Arial", 8), text_color=_T3
                             ).pack(side="right", padx=8, pady=4)

                self_inner._sig_scroll = ctk.CTkScrollableFrame(
                    sig_outer, fg_color="transparent",
                    height=58, orientation="horizontal")
                self_inner._sig_scroll.pack(fill="x", padx=6, pady=(0, 6))
                self_inner._sig_placeholder = ctk.CTkLabel(
                    self_inner._sig_scroll,
                    text="Waiting for signals…",
                    font=("Arial", 9), text_color=_T3)
                self_inner._sig_placeholder.pack(padx=8, pady=8)

                # ── Perp Risk + Risk Exposure (2-col) ─────────────────────────
                mid = ctk.CTkFrame(tab_dash, fg_color="transparent")
                mid.grid(row=1, column=0, sticky="ew", padx=4, pady=(0, 4))
                mid.grid_columnconfigure(0, weight=1)
                mid.grid_columnconfigure(1, weight=1)

                risk_frame = ctk.CTkFrame(mid, fg_color=_BG2, corner_radius=8)
                risk_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

                risk_hdr = ctk.CTkFrame(risk_frame, fg_color=_BG3,
                                        corner_radius=6, height=26)
                risk_hdr.pack(fill="x", padx=6, pady=(6, 4))
                risk_hdr.pack_propagate(False)
                ctk.CTkLabel(risk_hdr, text="⚡  Perp Risk & Context",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)

                risk_body = ctk.CTkFrame(risk_frame, fg_color="transparent")
                risk_body.pack(fill="x", padx=8, pady=(0, 6))
                risk_body.grid_columnconfigure((0, 1, 2), weight=1)

                liq_col = ctk.CTkFrame(risk_body, fg_color=_BG3, corner_radius=6)
                liq_col.grid(row=0, column=0, padx=(0, 4), pady=2, sticky="ew")
                ctk.CTkLabel(liq_col, text="Liq Price",
                             font=("Arial", 8), text_color=_T3
                             ).pack(pady=(4, 0))
                self_inner._liq_price_lbl = ctk.CTkLabel(
                    liq_col, text="—",
                    font=("Arial", 13, "bold"), text_color=_T1)
                self_inner._liq_price_lbl.pack(pady=(0, 2))
                self_inner._liq_proximity_lbl = ctk.CTkLabel(
                    liq_col, text="",
                    font=("Arial", 8), text_color=_T3)
                self_inner._liq_proximity_lbl.pack(pady=(0, 4))

                mrg_col = ctk.CTkFrame(risk_body, fg_color=_BG3, corner_radius=6)
                mrg_col.grid(row=0, column=1, padx=4, pady=2, sticky="ew")
                ctk.CTkLabel(mrg_col, text="Margin Health",
                             font=("Arial", 8), text_color=_T3
                             ).pack(pady=(4, 1))
                self_inner._margin_bar = ctk.CTkProgressBar(
                    mrg_col, width=110, height=10, corner_radius=4,
                    progress_color=_GRN, fg_color=_BG0)
                self_inner._margin_bar.set(0)
                self_inner._margin_bar.pack(pady=(0, 2), padx=6)
                self_inner._margin_pct_lbl = ctk.CTkLabel(
                    mrg_col, text="—",
                    font=("Arial", 10, "bold"), text_color=_T1)
                self_inner._margin_pct_lbl.pack(pady=(0, 4))

                fnd_col = ctk.CTkFrame(risk_body, fg_color=_BG3, corner_radius=6)
                fnd_col.grid(row=0, column=2, padx=(4, 0), pady=2, sticky="ew")
                ctk.CTkLabel(fnd_col, text="Funding Rate",
                             font=("Arial", 8), text_color=_T3
                             ).pack(pady=(4, 0))
                self_inner._funding_rate_lbl = ctk.CTkLabel(
                    fnd_col, text="—",
                    font=("Arial", 13, "bold"), text_color=_T1)
                self_inner._funding_rate_lbl.pack(pady=(0, 0))
                self_inner._funding_countdown_lbl = ctk.CTkLabel(
                    fnd_col, text="next: —",
                    font=("Arial", 8), text_color=_T3)
                self_inner._funding_countdown_lbl.pack(pady=(0, 4))

                expo_frame = ctk.CTkFrame(mid, fg_color=_BG2, corner_radius=8)
                expo_frame.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

                expo_hdr = ctk.CTkFrame(expo_frame, fg_color=_BG3,
                                        corner_radius=6, height=26)
                expo_hdr.pack(fill="x", padx=6, pady=(6, 4))
                expo_hdr.pack_propagate(False)
                ctk.CTkLabel(expo_hdr, text="🛡  Risk Exposure",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)

                expo_body = ctk.CTkFrame(expo_frame, fg_color="transparent")
                expo_body.pack(fill="x", padx=10, pady=(0, 6))

                def _expo_row(lbl_text):
                    row = ctk.CTkFrame(expo_body, fg_color="transparent")
                    row.pack(fill="x", pady=2)
                    ctk.CTkLabel(row, text=lbl_text, font=("Arial", 9),
                                 text_color=_T3, width=84, anchor="w"
                                 ).pack(side="left")
                    v = ctk.CTkLabel(row, text="—",
                                     font=("Arial", 9, "bold"), text_color=_T1)
                    v.pack(side="left", padx=4)
                    return v

                self_inner._risk_margin_lbl    = _expo_row("Margin used:")
                self_inner._risk_positions_lbl = _expo_row("Positions:")
                self_inner._risk_daily_lbl     = _expo_row("Daily loss:")
                self_inner._risk_warn_lbl = ctk.CTkLabel(
                    expo_body, text="",
                    font=("Arial", 8, "bold"), text_color=_RED)
                self_inner._risk_warn_lbl.pack(pady=(2, 0))

                # ── Session Dashboard ──────────────────────────────────────────
                sess_outer = ctk.CTkFrame(tab_dash, fg_color=_BG2, corner_radius=8)
                sess_outer.grid(row=2, column=0, sticky="nsew", padx=4, pady=(0, 4))

                sess_hdr = ctk.CTkFrame(sess_outer, fg_color=_BG3,
                                        corner_radius=6, height=26)
                sess_hdr.pack(fill="x", padx=6, pady=(6, 4))
                sess_hdr.pack_propagate(False)
                ctk.CTkLabel(sess_hdr, text="📊  Session Dashboard",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)
                ctk.CTkButton(
                    sess_hdr, text="Reset", width=46, height=20, corner_radius=4,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T3, font=("Arial", 8),
                    command=self_inner._reset_session,
                ).pack(side="right", padx=6, pady=3)

                sess_grid = ctk.CTkFrame(sess_outer, fg_color="transparent")
                sess_grid.pack(fill="x", padx=8, pady=(0, 2))
                sess_grid.grid_columnconfigure((0, 1), weight=1)

                def _sc(r, c, lbl):
                    f = ctk.CTkFrame(sess_grid, fg_color=_BG3, corner_radius=5)
                    f.grid(row=r, column=c, padx=3, pady=2, sticky="ew")
                    ctk.CTkLabel(f, text=lbl, font=("Arial", 8),
                                 text_color=_T3).pack(pady=(4, 0))
                    v = ctk.CTkLabel(f, text="—",
                                     font=("Arial", 11, "bold"), text_color=_T1)
                    v.pack(pady=(0, 4))
                    return v

                self_inner._sess_count_lbl = _sc(0, 0, "Trades")
                self_inner._sess_wr_lbl    = _sc(0, 1, "Win Rate")
                self_inner._sess_pf_lbl    = _sc(1, 0, "Profit Factor")
                self_inner._sess_dd_lbl    = _sc(1, 1, "Max Drawdown")
                self_inner._sess_avg_lbl   = _sc(2, 0, "Avg Trade")
                self_inner._sess_best_lbl  = _sc(2, 1, "Best Trade")

                self_inner._equity_canvas = _tk.Canvas(
                    sess_outer, bg="#f0f0f0", height=68,
                    highlightthickness=1, highlightbackground=_BG3)
                self_inner._equity_canvas.pack(fill="x", padx=8, pady=(2, 6))

                # ════════════════════════════════════════════════════════════════
                # Sub-tab 3 — "⚙️ Config": Strategy selectors + Exec config
                # ════════════════════════════════════════════════════════════════
                tab_cfg.grid_rowconfigure(0, weight=0)   # auto strategy
                tab_cfg.grid_rowconfigure(1, weight=0)   # exec config
                tab_cfg.grid_rowconfigure(2, weight=1)   # spacer
                tab_cfg.grid_columnconfigure(0, weight=1)

                # ── Autonomous Strategy Selectors ──────────────────────────────
                auto_frame = ctk.CTkFrame(tab_cfg, fg_color=_BG2, corner_radius=8)
                auto_frame.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 4))

                auto_hdr = ctk.CTkFrame(auto_frame, fg_color=_BG3,
                                        corner_radius=6, height=26)
                auto_hdr.pack(fill="x", padx=6, pady=(6, 4))
                auto_hdr.pack_propagate(False)
                ctk.CTkLabel(auto_hdr, text="🤖  Autonomous Strategy",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)

                auto_row = ctk.CTkFrame(auto_frame, fg_color="transparent")
                auto_row.pack(fill="x", padx=6, pady=(0, 6))

                ctk.CTkLabel(auto_row, text="Entry:",
                             font=("Arial", 9), text_color=_T3
                             ).pack(side="left", padx=(6, 2))
                self_inner._auto_entry_menu = ctk.CTkOptionMenu(
                    auto_row,
                    values=["— current rules —"],
                    width=140, height=26,
                    fg_color=_BG3, button_color=_BG3,
                    button_hover_color="#d5d5d5",
                    text_color=_T1, dropdown_fg_color=_BG1,
                    dropdown_hover_color=_BG3,
                    dropdown_text_color=_T1,
                    font=("Arial", 9),
                    command=self_inner._on_auto_entry_changed,
                )
                self_inner._auto_entry_menu.pack(side="left", padx=(0, 6))

                ctk.CTkLabel(auto_row, text="Exit:",
                             font=("Arial", 9), text_color=_T3
                             ).pack(side="left", padx=(0, 2))
                self_inner._auto_exit_menu = ctk.CTkOptionMenu(
                    auto_row,
                    values=["TP / SL", "Reverse on Signal", "Partial TP"],
                    width=130, height=26,
                    fg_color=_BG3, button_color=_BG3,
                    button_hover_color="#d5d5d5",
                    text_color=_T1, dropdown_fg_color=_BG1,
                    dropdown_hover_color=_BG3,
                    dropdown_text_color=_T1,
                    font=("Arial", 9),
                    command=self_inner._on_auto_exit_changed,
                )
                self_inner._auto_exit_menu.pack(side="left", padx=(0, 4))

                ctk.CTkButton(
                    auto_row, text="↺", width=26, height=26, corner_radius=4,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 10),
                    command=self_inner._refresh_auto_entry_list,
                ).pack(side="left")

                # ── Execution Config ───────────────────────────────────────────
                cfg_outer = ctk.CTkFrame(tab_cfg, fg_color=_BG2, corner_radius=8)
                cfg_outer.grid(row=1, column=0, sticky="ew", padx=4, pady=(0, 4))

                cfg_hdr = ctk.CTkFrame(cfg_outer, fg_color=_BG3,
                                       corner_radius=6, height=26)
                cfg_hdr.pack(fill="x", padx=6, pady=(6, 2))
                cfg_hdr.pack_propagate(False)
                ctk.CTkLabel(cfg_hdr, text="⚙  Execution Config",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(side="left", padx=8, pady=4)
                self_inner._t_status_lbl = ctk.CTkLabel(
                    cfg_hdr,
                    text="● Disconnected  —  click Connect in the sidebar",
                    font=("Arial", 9), text_color=_T3)
                self_inner._t_status_lbl.pack(side="right", padx=8, pady=4)

                def _lbl(p, t):
                    ctk.CTkLabel(p, text=t, font=("Arial", 9),
                                 text_color=_T3).pack(side="left", padx=(8, 2))

                def _ent(p, w=64, val=""):
                    e = ctk.CTkEntry(p, width=w,
                                     fg_color=_BG1, border_color=_BG3,
                                     text_color=_T1, font=("Arial", 11))
                    e.insert(0, str(val))
                    e.pack(side="left")
                    return e

                strat_row = ctk.CTkFrame(cfg_outer, fg_color=_BG3, corner_radius=5)
                strat_row.pack(fill="x", padx=6, pady=(2, 0))
                ctk.CTkLabel(strat_row, text="Active Strategy:",
                             font=("Arial", 9), text_color=_T3
                             ).pack(side="left", padx=(8, 4), pady=5)
                self_inner._strat_indicator_lbl = ctk.CTkLabel(
                    strat_row, text="—  (apply config to refresh)",
                    font=("Arial", 9, "bold"), text_color=_T2)
                self_inner._strat_indicator_lbl.pack(side="left", pady=5)
                ctk.CTkButton(
                    strat_row, text="⚡ Quick Switch",
                    width=110, height=22, corner_radius=4,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 9),
                    command=self_inner._quick_strategy_switch_popup,
                ).pack(side="right", padx=(0, 8), pady=5)

                row2 = ctk.CTkFrame(cfg_outer, fg_color="transparent")
                row2.pack(fill="x", padx=6, pady=(4, 6))
                _lbl(row2, "Max Pos")
                self_inner._cfg_maxpos = _ent(row2, 40, "3")
                _lbl(row2, "Daily Loss %")
                self_inner._cfg_daily  = _ent(row2, 48, "5.0")
                _lbl(row2, "Paper $")
                self_inner._cfg_paper  = _ent(row2, 72, "10000")

                ctk.CTkButton(
                    row2, text="Apply Config",
                    width=100, height=26, corner_radius=5,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T1, font=("Arial", 10, "bold"),
                    command=self_inner._apply_exec_config,
                ).pack(side="left", padx=(10, 0))

                self_inner._cfg_status_lbl = ctk.CTkLabel(
                    row2, text="", font=("Arial", 9), text_color=_GRN)
                self_inner._cfg_status_lbl.pack(side="left", padx=8)

                # Populate entry strategy list from saved files
                self_inner.after(200, self_inner._refresh_auto_entry_list)

            # ── Autonomous selector helpers ───────────────────────────────────

            def _refresh_auto_entry_list(self_inner):
                """Repopulate the Entry Strategy menu from saved .json files."""
                strat_dir = STRATEGIES_DIR
                files = sorted(
                    p.stem for p in strat_dir.glob("*.json")
                    if not p.stem.startswith("ml_")
                    and p.stem not in ("paper_trading_state",)
                )
                options = ["— current rules —"] + files
                self_inner._auto_entry_menu.configure(values=options)

                cur = self_inner._auto_entry_menu.get()
                if cur not in options:
                    self_inner._auto_entry_menu.set("— current rules —")

            def _on_auto_entry_changed(self_inner, value: str):
                if value == "— current rules —":
                    return
                # Attempt to load the selected strategy file
                strat_dir = STRATEGIES_DIR
                path = strat_dir / f"{value}.json"
                if not path.exists():
                    self_inner._tlog(
                        f"Strategy file not found: {value}.json", "warn")
                    return
                try:
                    load_fn = getattr(self_inner, "load_strategy_file", None)
                    if load_fn:
                        load_fn(str(path))
                        self_inner._tlog(
                            f"Auto-loaded entry strategy: {value}", "info")
                    else:
                        self_inner._tlog(
                            f"Entry strategy selected: {value}  "
                            "(load manually via Strategy Builder)", "warn")
                except Exception as exc:
                    self_inner._tlog(
                        f"Failed to load strategy {value}: {exc}", "err")

            def _on_auto_exit_changed(self_inner, value: str):
                # Sync with exec_exit_mode_var if it exists
                evar = getattr(self_inner, "exec_exit_mode_var", None)
                if evar is not None:
                    try:
                        evar.set(value)
                    except Exception:
                        pass
                self_inner._tlog(f"Exit mode → {value}", "info")

            def _snapshot_auto_vars(self_inner) -> dict:
                """Snapshot autonomous selector values (main-thread safe)."""
                return {
                    "entry_strategy": self_inner._auto_entry_menu.get(),
                    "exit_mode": self_inner._auto_exit_menu.get(),
                }

            # ── Manual Trade Panel ────────────────────────────────────────────

            def _on_mt_side_changed(self_inner, value: str):
                c = _GRN if value == "BUY" else _RED
                h = _GRN2 if value == "BUY" else _RED2
                self_inner._mt_side_btn.configure(
                    selected_color=c, selected_hover_color=h)
                self_inner._recalc_trade()

            def _recalc_trade(self_inner):
                try:
                    with self_inner._data_lock:
                        bal = self_inner._t_balance or 0.0
                    lev = float(self_inner._mt_lev_entry.get() or 1.0)
                    tp  = float(self_inner._mt_tp_entry.get()  or 0.0)
                    sl  = float(self_inner._mt_sl_entry.get()  or 1.0)
                    qty_raw = self_inner._mt_qty_entry.get().strip()

                    sl_frac = max(sl / 100.0, 0.0001)
                    if not qty_raw or qty_raw.lower() == "auto":
                        risk_usdt = bal * 0.01
                        notional  = risk_usdt / sl_frac
                    else:
                        notional  = float(qty_raw)
                        risk_usdt = notional * sl_frac

                    margin = notional / max(lev, 1.0)
                    rr     = (tp / sl) if sl > 0 and tp > 0 else 0.0

                    self_inner._calc_qty_lbl.configure(
                        text=f"{notional:,.2f}")
                    self_inner._calc_margin_lbl.configure(
                        text=f"${margin:,.2f}")
                    self_inner._calc_risk_lbl.configure(
                        text=f"${risk_usdt:,.2f}",
                        text_color=_RED if bal > 0 and risk_usdt > bal * 0.02
                        else _T1)
                    self_inner._calc_rr_lbl.configure(
                        text=f"1 : {rr:.2f}" if rr > 0 else "—",
                        text_color=(_GRN if rr >= 2.0
                                    else (_YLW if rr >= 1.0 else _T1)))
                    self_inner._calc_detail_lbl.configure(
                        text=(f"Notional: ${notional:,.0f}  |  "
                              f"Margin: ${margin:,.0f}  |  Lev: {lev:.0f}×"),
                        text_color=_T3)
                except (ValueError, ZeroDivisionError):
                    pass

            def _open_manual_trade(self_inner):
                engine = self_inner._exec_engine
                if engine is None:
                    self_inner._tlog("Enable trading first", "warn")
                    return
                asset = self_inner._mt_asset_entry.get().strip().upper()
                if not asset:
                    self_inner._tlog("Enter an asset symbol", "warn")
                    return
                signal = ("BULL" if self_inner._mt_side_btn.get() == "BUY"
                          else "BEAR")
                try:
                    lev = float(self_inner._mt_lev_entry.get() or 1.0)
                    tp  = float(self_inner._mt_tp_entry.get()  or 0.0)
                    sl  = float(self_inner._mt_sl_entry.get()  or 1.0)
                except ValueError:
                    self_inner._tlog("Invalid Lev/TP/SL value", "warn")
                    return

                self_inner._live_trade_config.update({
                    "sl_pct": sl, "tp_pct": tp, "leverage": lev})
                self_inner._mt_open_btn.configure(
                    state="disabled", text="⏳")
                self_inner._mt_status_lbl.configure(
                    text="Sending…", text_color=_YLW)

                def _worker():
                    try:
                        result = engine.open(
                            symbol=asset, signal=signal,
                            source="manual:trade_panel")
                    except Exception as exc:
                        logger.error("manual trade %s: %s", asset, exc)
                        result = None
                        self_inner.after(0, self_inner._tlog,
                                         f"Manual trade error: {exc}", "err")
                    self_inner.after(0, _done, result)

                def _done(result):
                    self_inner._mt_open_btn.configure(
                        state="normal", text="⚡ Open Now")
                    if result is None:
                        self_inner._mt_status_lbl.configure(
                            text="Error", text_color=_RED)
                        return
                    action = getattr(result, "action", "")
                    if action in ("opened", "reversed"):
                        self_inner._mt_status_lbl.configure(
                            text="Opened", text_color=_GRN)
                    elif action == "rejected":
                        reason = getattr(result, "reason", "rejected")
                        self_inner._mt_status_lbl.configure(
                            text=f"Rejected: {reason}", text_color=_RED)
                    else:
                        self_inner._mt_status_lbl.configure(
                            text=action or "done", text_color=_T3)
                    self_inner.push_signal_result(result)

                threading.Thread(target=_worker, daemon=True).start()

            # ── SL Management ─────────────────────────────────────────────────

            def _set_breakeven_sl(self_inner):
                sel = self_inner._t_pos_tree.selection()
                if not sel:
                    self_inner._tlog("Select a position first", "warn")
                    return
                vals = self_inner._t_pos_tree.item(sel[0], "values")
                if not vals:
                    return
                symbol = str(vals[0]).strip()
                try:
                    entry_price = float(str(vals[3]).strip())
                except ValueError:
                    self_inner._tlog("Cannot parse entry price", "warn")
                    return
                engine = self_inner._exec_engine
                if engine is None:
                    self_inner._tlog("Trading not enabled", "warn")
                    return

                def _worker():
                    try:
                        if hasattr(engine, "set_sl"):
                            engine.set_sl(symbol, price=entry_price,
                                          source="manual:be_sl")
                        self_inner.after(
                            0, self_inner._tlog,
                            f"BE SL set for {symbol} @ {entry_price:.4f}")
                    except Exception as exc:
                        self_inner.after(0, self_inner._tlog,
                                         f"BE SL error {symbol}: {exc}", "err")

                threading.Thread(target=_worker, daemon=True).start()

            def _toggle_trailing_sl(self_inner):
                sel = self_inner._t_pos_tree.selection()
                if not sel:
                    self_inner._tlog("Select a position first", "warn")
                    return
                vals   = self_inner._t_pos_tree.item(sel[0], "values")
                symbol = str(vals[0]).strip() if vals else ""
                if not symbol:
                    return
                if symbol in self_inner._trailing_sl_syms:
                    self_inner._trailing_sl_syms.discard(symbol)
                    self_inner._trail_sl_btn.configure(
                        fg_color=_BG3, hover_color="#d5d5d5",
                        text_color=_T2)
                    self_inner._tlog(f"Trailing SL OFF — {symbol}")
                else:
                    self_inner._trailing_sl_syms.add(symbol)
                    self_inner._trail_sl_btn.configure(
                        fg_color=_YLW, hover_color=_YLW2,
                        text_color="#ffffff")
                    self_inner._tlog(f"Trailing SL ON — {symbol}")

            # ── Scale In / Out ────────────────────────────────────────────────

            def _scale_in(self_inner):
                sel = self_inner._t_pos_tree.selection()
                if not sel:
                    self_inner._tlog("Select a position to scale into", "warn")
                    return
                vals   = self_inner._t_pos_tree.item(sel[0], "values")
                symbol = str(vals[0]).strip() if vals else ""
                side   = str(vals[1]).strip() if vals else ""
                if not symbol:
                    return
                engine = self_inner._exec_engine
                if engine is None:
                    self_inner._tlog("Trading not enabled", "warn")
                    return
                signal = ("BULL" if side.upper() in ("BUY", "LONG", "BULL")
                          else "BEAR")

                def _worker():
                    try:
                        result = engine.open(
                            symbol=symbol, signal=signal,
                            source="manual:scale_in")
                        self_inner.after(
                            0, self_inner.push_signal_result, result)
                    except Exception as exc:
                        self_inner.after(
                            0, self_inner._tlog,
                            f"Scale in error {symbol}: {exc}", "err")

                threading.Thread(target=_worker, daemon=True).start()
                self_inner._tlog(f"Scale in → {symbol} {signal}…")

            def _scale_out(self_inner):
                sel = self_inner._t_pos_tree.selection()
                if not sel:
                    self_inner._tlog("Select a position to scale out of", "warn")
                    return
                vals   = self_inner._t_pos_tree.item(sel[0], "values")
                symbol = str(vals[0]).strip() if vals else ""
                size_s = str(vals[2]).strip() if vals else "0"
                if not symbol:
                    return
                engine = self_inner._exec_engine
                if engine is None:
                    self_inner._tlog("Trading not enabled", "warn")
                    return
                try:
                    close_qty = float(size_s) / 2.0
                except ValueError:
                    close_qty = None

                def _worker():
                    try:
                        if close_qty is not None and hasattr(engine, "close"):
                            import inspect
                            sig = inspect.signature(engine.close)
                            if "qty" in sig.parameters:
                                result = engine.close(
                                    symbol, qty=close_qty,
                                    source="manual:scale_out")
                            else:
                                result = engine.close(
                                    symbol, source="manual:scale_out")
                        else:
                            result = engine.close(
                                symbol, source="manual:scale_out")
                        self_inner.after(
                            0, self_inner.push_signal_result, result)
                    except Exception as exc:
                        self_inner.after(
                            0, self_inner._tlog,
                            f"Scale out error {symbol}: {exc}", "err")

                threading.Thread(target=_worker, daemon=True).start()
                self_inner._tlog(f"Scale out 50% → {symbol}…")

            # ── Trade Notes / Journal ─────────────────────────────────────────

            def _add_trade_note(self_inner):
                sel = self_inner._t_ord_tree.selection()
                if not sel:
                    self_inner._tlog("Select an order to annotate", "warn")
                    return
                vals     = self_inner._t_ord_tree.item(sel[0], "values")
                symbol   = str(vals[0]).strip() if vals else ""
                time_str = str(vals[7]).strip() if vals and len(vals) > 7 else ""
                note_key = f"{symbol}_{time_str}"
                existing = self_inner._trade_notes.get(note_key, "")

                dlg = ctk.CTkToplevel(self_inner)
                dlg.title(f"Note — {symbol}")
                dlg.geometry("360x190")
                dlg.grab_set()

                ctk.CTkLabel(dlg,
                             text=f"Note for {symbol} @ {time_str}",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(padx=12, pady=(12, 6))
                note_box = ctk.CTkTextbox(
                    dlg, height=80,
                    fg_color=_BG1, text_color=_T1, font=("Arial", 10))
                note_box.pack(fill="x", padx=12, pady=(0, 8))
                if existing:
                    note_box.insert("end", existing)

                btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
                btn_row.pack(fill="x", padx=12, pady=(0, 10))

                def _save():
                    note = note_box.get("1.0", "end").strip()
                    self_inner._trade_notes[note_key] = note
                    if self_inner._trade_store is not None:
                        try:
                            self_inner._trade_store.save_note(note_key, note)
                        except Exception:
                            pass
                    short = note[:18] + ("…" if len(note) > 18 else "")
                    self_inner._t_ord_tree.item(
                        sel[0],
                        values=(*vals[:8], short))
                    self_inner._tlog(f"Note saved — {symbol}")
                    dlg.destroy()

                ctk.CTkButton(
                    btn_row, text="Save", width=90, height=28,
                    fg_color=_GRN, hover_color=_GRN2,
                    text_color="#ffffff", font=("Arial", 10, "bold"),
                    command=_save).pack(side="right")
                ctk.CTkButton(
                    btn_row, text="Cancel", width=80, height=28,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 10),
                    command=dlg.destroy).pack(side="right", padx=(0, 6))

            # ── Signal Status Panel ───────────────────────────────────────────

            def push_signal_status(self_inner, asset: str, signal: str,
                                   mtf_score: float = 0.0,
                                   ts: str = "") -> None:
                """Called from any thread after a signal scan completes."""
                if not ts:
                    ts = datetime.now().strftime("%H:%M:%S")
                self_inner.after(
                    0, self_inner._update_signal_widget,
                    asset, signal, mtf_score, ts)

            def _update_signal_widget(self_inner, asset: str, signal: str,
                                      mtf_score: float, ts: str) -> None:
                try:
                    self_inner._sig_placeholder.pack_forget()
                except Exception:
                    pass

                if asset not in self_inner._signal_widgets:
                    f = ctk.CTkFrame(self_inner._sig_scroll,
                                     fg_color=_BG3, corner_radius=8)
                    f.pack(side="left", padx=4, pady=4)
                    _al = ctk.CTkLabel(f, text=asset,
                                       font=("Arial", 9, "bold"),
                                       text_color=_T2)
                    _al.pack(padx=8, pady=(4, 0))
                    _sl = ctk.CTkLabel(f, text="—",
                                       font=("Arial", 11, "bold"),
                                       text_color=_T1)
                    _sl.pack(padx=8, pady=0)
                    _scl = ctk.CTkLabel(f, text="—",
                                        font=("Arial", 8), text_color=_T3)
                    _scl.pack(padx=8, pady=0)
                    _tl = ctk.CTkLabel(f, text="—",
                                       font=("Arial", 8), text_color=_T3)
                    _tl.pack(padx=8, pady=(0, 4))
                    self_inner._signal_widgets[asset] = (f, _sl, _scl, _tl)

                f, _sl, _scl, _tl = self_inner._signal_widgets[asset]
                if signal == "BULL":
                    sc, st = _GRN, "▲ BULL"
                    f.configure(fg_color="#e8f5e9")
                elif signal == "BEAR":
                    sc, st = _RED, "▼ BEAR"
                    f.configure(fg_color="#ffebee")
                else:
                    sc, st = _T3, "— FLAT"
                    f.configure(fg_color=_BG3)
                _sl.configure(text=st, text_color=sc)
                _scl.configure(
                    text=f"Score: {mtf_score:+.2f}",
                    text_color=(_GRN if mtf_score > 0
                                else (_RED if mtf_score < 0 else _T3)))
                _tl.configure(text=ts)

            # ── Risk Exposure Overview ────────────────────────────────────────

            def _update_risk_exposure(self_inner):
                with self_inner._data_lock:
                    positions = list(self_inner._t_positions)
                    bal       = self_inner._t_balance or 0.0
                    pnl       = self_inner._t_daily_pnl or 0.0
                cfg       = self_inner._live_trade_config
                max_pos   = cfg.get("max_positions", 3)
                daily_lim = cfg.get("daily_loss_pct", 5.0)

                total_margin = 0.0
                for p in positions:
                    try:
                        lev   = float(getattr(p, "leverage", 1) or 1)
                        size  = float(getattr(p, "size",     0) or 0)
                        avg   = float(getattr(p, "avg_price", 0) or 0)
                        total_margin += abs(size * avg) / max(lev, 1.0)
                    except Exception:
                        pass

                n_pos = len(positions)
                lbl_m = getattr(self_inner, "_risk_margin_lbl",    None)
                lbl_p = getattr(self_inner, "_risk_positions_lbl", None)
                lbl_d = getattr(self_inner, "_risk_daily_lbl",     None)
                lbl_w = getattr(self_inner, "_risk_warn_lbl",      None)

                if lbl_m:
                    lbl_m.configure(
                        text=f"${total_margin:,.0f}",
                        text_color=_YLW if total_margin > bal * 0.3 else _T1)
                if lbl_p:
                    pc = (_RED if n_pos >= max_pos
                          else (_YLW if n_pos >= max_pos - 1 else _T1))
                    lbl_p.configure(
                        text=f"{n_pos} / {max_pos}", text_color=pc)
                if lbl_d:
                    dlim_val = bal * (daily_lim / 100.0)
                    used_pct = (abs(pnl) / dlim_val * 100
                                if dlim_val > 0 and pnl < 0 else 0.0)
                    dc = (_RED if used_pct >= 80
                          else (_YLW if used_pct >= 50 else _GRN))
                    lbl_d.configure(
                        text=f"{used_pct:.0f}% of {daily_lim}% limit",
                        text_color=dc)
                if lbl_w:
                    warns = []
                    if n_pos >= max_pos:
                        warns.append("MAX POS REACHED")
                    if bal > 0 and pnl < -(bal * daily_lim / 100.0):
                        warns.append("DAILY LIMIT HIT")
                    lbl_w.configure(
                        text=" | ".join(warns) if warns else "",
                        text_color=_RED)

            # ── Session Dashboard ─────────────────────────────────────────────

            def _record_session_trade(self_inner, pnl: float) -> None:
                self_inner._session_trades.append(
                    {"pnl": pnl, "ts": datetime.now()})
                self_inner.after(0, self_inner._update_session_dashboard)

            def _reset_session(self_inner):
                self_inner._session_trades.clear()
                self_inner._update_session_dashboard()
                self_inner._tlog("Session stats reset")

            def _update_session_dashboard(self_inner):
                trades = self_inner._session_trades
                n      = len(trades)
                if n == 0:
                    for lbl in (self_inner._sess_count_lbl,
                                self_inner._sess_wr_lbl,
                                self_inner._sess_pf_lbl,
                                self_inner._sess_dd_lbl,
                                self_inner._sess_avg_lbl,
                                self_inner._sess_best_lbl):
                        lbl.configure(text="—", text_color=_T1)
                    self_inner._st_sess_trades.configure(
                        text="0", text_color=_T1)
                    self_inner._st_sess_winrate.configure(
                        text="—", text_color=_T1)
                    self_inner._st_sess_pnl.configure(
                        text="$0", text_color=_T1)
                    self_inner._draw_equity_curve([])
                    return

                wins    = [t["pnl"] for t in trades if t["pnl"] > 0]
                losses  = [t["pnl"] for t in trades if t["pnl"] <= 0]
                wr      = len(wins) / n * 100
                gross_p = sum(wins)   if wins   else 0.0
                gross_l = abs(sum(losses)) if losses else 0.0
                pf      = gross_p / gross_l if gross_l > 0 else float("inf")
                avg     = sum(t["pnl"] for t in trades) / n
                best    = max(t["pnl"] for t in trades)
                total   = sum(t["pnl"] for t in trades)

                peak = running = max_dd = 0.0
                equity_curve = []
                for t in trades:
                    running += t["pnl"]
                    equity_curve.append(running)
                    if running > peak:
                        peak = running
                    dd = peak - running
                    if dd > max_dd:
                        max_dd = dd

                self_inner._sess_count_lbl.configure(
                    text=str(n), text_color=_T1)
                self_inner._sess_wr_lbl.configure(
                    text=f"{wr:.0f}%",
                    text_color=_GRN if wr >= 50 else _RED)
                self_inner._sess_pf_lbl.configure(
                    text=f"{pf:.2f}" if pf != float("inf") else "∞",
                    text_color=(_GRN if pf >= 1.5
                                else (_YLW if pf >= 1.0 else _RED)))
                self_inner._sess_dd_lbl.configure(
                    text=f"-${max_dd:.2f}",
                    text_color=_RED if max_dd > 0 else _T1)
                self_inner._sess_avg_lbl.configure(
                    text=f"{'+' if avg >= 0 else ''}${avg:.2f}",
                    text_color=_GRN if avg > 0 else _RED)
                self_inner._sess_best_lbl.configure(
                    text=f"+${best:.2f}",
                    text_color=_GRN if best > 0 else _T1)
                self_inner._st_sess_trades.configure(
                    text=str(n), text_color=_T1)
                self_inner._st_sess_winrate.configure(
                    text=f"{wr:.0f}%",
                    text_color=_GRN if wr >= 50 else _RED)
                self_inner._st_sess_pnl.configure(
                    text=f"{'+' if total >= 0 else ''}${total:.2f}",
                    text_color=_GRN if total >= 0 else _RED)
                self_inner._draw_equity_curve(equity_curve)

            def _draw_equity_curve(self_inner, equity_curve: list) -> None:
                canvas = getattr(self_inner, "_equity_canvas", None)
                if canvas is None:
                    return
                canvas.delete("all")
                if not equity_curve or len(equity_curve) < 2:
                    canvas.create_text(
                        140, 34, text="No trades yet",
                        fill="#aaaaaa", font=("Arial", 9))
                    return
                w   = canvas.winfo_width() or 270
                h   = canvas.winfo_height() or 68
                pad = 10
                mn  = min(equity_curve)
                mx  = max(equity_curve)
                spn = mx - mn if mx != mn else 1.0
                pts = []
                for i, val in enumerate(equity_curve):
                    x = pad + (i / (len(equity_curve) - 1)) * (w - 2 * pad)
                    y = (h - pad) - ((val - mn) / spn) * (h - 2 * pad)
                    pts.append((x, y))
                if mn <= 0 <= mx:
                    y0 = (h - pad) - ((0 - mn) / spn) * (h - 2 * pad)
                    canvas.create_line(pad, y0, w - pad, y0,
                                       fill="#cccccc", dash=(4, 4))
                color = _GRN if equity_curve[-1] >= 0 else _RED
                for i in range(1, len(pts)):
                    canvas.create_line(
                        pts[i-1][0], pts[i-1][1],
                        pts[i][0],   pts[i][1],
                        fill=color, width=2)
                lx, ly = pts[-1]
                canvas.create_oval(lx - 3, ly - 3, lx + 3, ly + 3,
                                   fill=color, outline="")

            # ── Quick Strategy Switch ─────────────────────────────────────────

            def _quick_strategy_switch_popup(self_inner):
                strat_dir = STRATEGIES_DIR
                files = sorted(
                    p.stem for p in strat_dir.glob("*.json")
                    if not p.stem.startswith("ml_")
                    and p.stem not in ("paper_trading_state",
                                       "ml_tf_ui_state"))
                if not files:
                    self_inner._tlog("No saved strategies found", "warn")
                    return

                dlg = ctk.CTkToplevel(self_inner)
                dlg.title("Quick Strategy Switch")
                dlg.geometry("320x300")
                dlg.grab_set()

                ctk.CTkLabel(dlg, text="Select strategy to activate:",
                             font=("Arial", 10, "bold"), text_color=_T2
                             ).pack(padx=12, pady=(12, 6))
                scroll = ctk.CTkScrollableFrame(dlg, fg_color=_BG2)
                scroll.pack(fill="both", expand=True, padx=12, pady=(0, 8))

                def _do_switch(name):
                    try:
                        path    = strat_dir / f"{name}.json"
                        load_fn = getattr(self_inner, "load_strategy_file", None)
                        if load_fn:
                            load_fn(str(path))
                        self_inner._auto_entry_menu.set(name)
                        lbl = getattr(self_inner, "_strat_indicator_lbl", None)
                        if lbl:
                            lbl.configure(text=name, text_color=_T1)
                        self_inner._tlog(f"Quick switch → {name}")
                    except Exception as exc:
                        self_inner._tlog(f"Switch failed: {exc}", "err")
                    dlg.destroy()

                for fname in files:
                    ctk.CTkButton(
                        scroll, text=fname,
                        width=260, height=30, corner_radius=5,
                        fg_color=_BG3, hover_color="#d5d5d5",
                        text_color=_T1, font=("Arial", 10), anchor="w",
                        command=lambda n=fname: _do_switch(n),
                    ).pack(pady=2, padx=4, fill="x")

                ctk.CTkButton(
                    dlg, text="Cancel", width=100, height=28,
                    fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2, font=("Arial", 10),
                    command=dlg.destroy).pack(pady=(0, 8))

            # ── Connection ────────────────────────────────────────────────────

            def _toggle_connect(self_inner):
                if self_inner._connected:
                    self_inner._disconnect()
                else:
                    self_inner._do_connect()

            def _do_connect(self_inner):
                if self_inner._paper_mode:
                    self_inner._do_paper_connect()
                    return

                key    = os.environ.get("BYBIT_API_KEY",    "").strip()
                secret = os.environ.get("BYBIT_API_SECRET", "").strip()
                if not key or not secret:
                    self_inner._tlog(
                        "BYBIT_API_KEY / BYBIT_API_SECRET not set", "err")
                    return

                self_inner._t_connect_btn.configure(text="…", state="disabled")
                net = "testnet" if self_inner._testnet else "mainnet"
                self_inner._tlog(f"Connecting to Bybit {net}…")

                def _worker():
                    try:
                        from async_loop import run_sync
                        from bybit_client import AsyncBybitClient, BybitConfig
                        from state_store import StateStore
                        cfg    = BybitConfig(api_key=key, api_secret=secret,
                                             testnet=self_inner._testnet)
                        client = AsyncBybitClient(cfg)
                        ok     = run_sync(client.ping())
                        if ok:
                            store = StateStore()
                            self_inner.after(0, self_inner._on_connect_ok,
                                             client, store, key)
                        else:
                            self_inner.after(0, self_inner._on_connect_fail,
                                             "Ping failed — check API keys")
                    except Exception as exc:
                        self_inner.after(0, self_inner._on_connect_fail,
                                         str(exc))

                threading.Thread(target=_worker, daemon=True).start()

            def _do_paper_connect(self_inner):
                self_inner._t_connect_btn.configure(text="…", state="disabled")
                self_inner._tlog("Paper mode — connecting…")
                try:
                    from paper_client import PaperBybitClient
                    from state_store import StateStore
                    paper_bal = float(
                        self_inner._live_trade_config.get("paper_balance", 10_000.0))
                    client = PaperBybitClient(paper_balance=paper_bal)
                    store  = StateStore("paper_trading_state.db")
                    self_inner._on_connect_ok(client, store, "PAPER")
                    self_inner.restore_paper_from_waterfall(client)
                except Exception as exc:
                    self_inner._on_connect_fail(str(exc))
                    self_inner._t_connect_btn.configure(
                        text="Connect", state="normal",
                        fg_color=_GRN, hover_color=_GRN2)

            def _on_connect_ok(self_inner, client, store, key: str):
                self_inner._trade_client = client
                self_inner._trade_store  = store
                self_inner._connected    = True
                try:
                    self_inner._trade_notes = store.load_notes()
                except Exception:
                    pass

                is_paper = (key == "PAPER")
                if is_paper:
                    net, net_color, short = "PAPER", "#7c3aed", "(virtual)"
                elif self_inner._testnet:
                    net, net_color = "TESTNET", _YLW
                    short = f"…{key[-4:]}" if len(key) >= 4 else key
                else:
                    net, net_color = "MAINNET", _RED
                    short = f"…{key[-4:]}" if len(key) >= 4 else key

                self_inner._t_net_lbl.configure(
                    text=f"● {net}", text_color=net_color)
                self_inner._t_connect_btn.configure(
                    text="Disconnect", state="normal",
                    fg_color=_RED, hover_color=_RED2)
                self_inner._t_enable_btn.configure(state="normal")
                status_txt = (f"● Connected  {net}  {short}"
                              if is_paper
                              else f"● Connected  {net}  key={short}")
                self_inner._t_status_lbl.configure(
                    text=status_txt, text_color=_GRN)
                self_inner._tlog(f"Connected ({net})  {short}")

            def _on_connect_fail(self_inner, reason: str):
                self_inner._t_connect_btn.configure(
                    text="Connect", state="normal",
                    fg_color=_GRN, hover_color=_GRN2)
                self_inner._tlog(f"Connection failed: {reason}", "err")

            def _disconnect(self_inner):
                if self_inner._trading_en:
                    self_inner._disable_trading()
                if self_inner._trade_store:
                    try:
                        self_inner._trade_store.close()
                    except Exception:
                        pass
                self_inner._trade_client = None
                self_inner._trade_store  = None
                self_inner._connected    = False
                self_inner._t_connect_btn.configure(
                    text="Connect", state="normal",
                    fg_color=_GRN, hover_color=_GRN2)
                self_inner._t_enable_btn.configure(state="disabled")
                self_inner._t_status_lbl.configure(
                    text="● Disconnected  —  click Connect in the sidebar",
                    text_color=_T3)
                self_inner._tlog("Disconnected from Bybit", "warn")
                # Clear perp risk panel
                self_inner.after(0, self_inner._reset_perp_risk_widgets)

            def _on_t_net_change(self_inner, value: str):
                self_inner._paper_mode = (value == "Paper")
                self_inner._testnet    = False
                if value == "Paper":
                    self_inner._t_net_lbl.configure(
                        text="● PAPER", text_color="#7c3aed")
                else:
                    self_inner._t_net_lbl.configure(
                        text="● MAINNET", text_color=_RED)
                if self_inner._connected:
                    self_inner._tlog("Network changed — reconnect to apply",
                                     "warn")

            # ── Trading enable / disable ──────────────────────────────────────

            def _toggle_trading(self_inner):
                if self_inner._trading_en:
                    self_inner._disable_trading()
                else:
                    self_inner._enable_trading()

            def _refresh_strategy_indicator(self_inner, sl, tp, lev, exit_mode):
                strat      = getattr(self_inner, "strategy_var", None)
                strat_name = strat.get() if strat else "—"
                entry_m    = getattr(self_inner, "entry_mode_menu", None)
                entry_name = entry_m.get() if entry_m else "—"
                if exit_mode == "Reverse on Signal":
                    exit_txt = f"Reverse on Signal  ·  SL {sl}%"
                elif exit_mode == "Partial TP":
                    exit_txt = f"Partial TP  ·  TP {tp}%  SL {sl}%"
                else:
                    exit_txt = f"TP {tp}%  /  SL {sl}%"
                text = (f"{strat_name}   ·   {entry_name}   ·   "
                        f"{exit_txt}   ·   ×{lev} Lev")
                lbl = getattr(self_inner, "_strat_indicator_lbl", None)
                if lbl:
                    lbl.configure(text=text, text_color=_T1)

            def _apply_exec_config(self_inner):
                try:
                    sl    = float(self_inner.exec_sl_entry.get()       or 2.0)
                    tp    = float(self_inner.exec_tp_entry.get()       or 0.0)
                    lev   = float(self_inner.exec_leverage_entry.get() or 1.0)
                    maxp  = int(float(self_inner._cfg_maxpos.get()     or 3))
                    dlim  = float(self_inner._cfg_daily.get()          or 5.0)
                    paper = float(self_inner._cfg_paper.get()          or 10_000.0)
                    _evar = getattr(self_inner, "exec_exit_mode_var", None)
                    rev   = (_evar.get() == "Reverse on Signal") if _evar else False
                    exit_mode = _evar.get() if _evar else "TP / SL"
                except ValueError as exc:
                    self_inner._cfg_status_lbl.configure(
                        text=f"Invalid value: {exc}", text_color=_RED)
                    return

                self_inner._live_trade_config.update({
                    "sl_pct":        sl,
                    "tp_pct":        tp,
                    "leverage":      lev,
                    "sizing_mode":   "risk_pct",
                    "sizing_amount": 1.0,
                    "max_positions": maxp,
                    "daily_loss_pct": dlim,
                    "allow_reverse": rev,
                    "paper_balance": paper,
                })
                if self_inner._exec_engine is not None:
                    self_inner._exec_engine._allow_reverse = rev

                tp_txt = f"{tp}%" if not rev else "signal exit"
                self_inner._cfg_status_lbl.configure(
                    text=f"✓ Applied — SL {sl}%  TP {tp_txt}  Lev {lev}x",
                    text_color=_GRN)
                self_inner._tlog(
                    f"Config applied — SL {sl}%  TP {tp_txt}  Lev {lev}x  "
                    f"MaxPos {maxp}  DailyLimit {dlim}%  "
                    f"Reverse {'on' if rev else 'off'}")
                self_inner._refresh_strategy_indicator(sl, tp, lev, exit_mode)

                # Keep exit mode selector in sync
                try:
                    self_inner._auto_exit_menu.set(exit_mode)
                except Exception:
                    pass

            def _enable_trading(self_inner):
                if not self_inner._connected:
                    self_inner._tlog("Not connected — connect first", "err")
                    return
                self_inner._apply_exec_config()
                cfg = self_inner._live_trade_config
                try:
                    from risk_manager import RiskConfig
                    from quant_overlay import QuantConfig as _QC
                    mode  = cfg["sizing_mode"]
                    _qcfg = getattr(self_inner, "_quant_cfg", _QC())
                    rc = RiskConfig(
                        sizing_mode          = mode,
                        risk_per_trade_pct   = cfg["sizing_amount"] if mode == "risk_pct"    else 1.0,
                        account_pct          = cfg["sizing_amount"] if mode == "account_pct" else 5.0,
                        fixed_usdt           = cfg["sizing_amount"] if mode == "fixed_usdt"  else 100.0,
                        default_leverage     = cfg["leverage"],
                        default_sl_pct       = cfg["sl_pct"],
                        max_open_positions   = cfg["max_positions"],
                        daily_loss_limit_pct = cfg["daily_loss_pct"],
                        use_meta             = _qcfg.use_meta,
                        meta_p0              = _qcfg.meta_p0,
                        meta_p_skip          = _qcfg.meta_p_skip,
                    )
                    if self_inner._paper_mode:
                        from live_bridge import build_paper_engine
                        engine = build_paper_engine(
                            paper_client = self_inner._trade_client,
                            store        = self_inner._trade_store,
                            risk_config  = rc,
                        )
                    else:
                        from live_bridge import build_execution_engine
                        engine = build_execution_engine(
                            testnet     = self_inner._testnet,
                            risk_config = rc,
                            db_path     = "trading_state.db",
                        )
                    engine._allow_reverse   = cfg["allow_reverse"]
                    self_inner._exec_engine = engine
                    self_inner._trading_en  = True
                    self_inner._t_enable_btn.configure(
                        text="Disable", fg_color=_RED, hover_color=_RED2,
                        text_color="#ffffff")
                    self_inner._t_status_lbl.configure(
                        text=self_inner._t_status_lbl.cget("text") + "  ● TRADING ON",
                        text_color=_GRN)
                    prefix = "Paper trading" if self_inner._paper_mode else "Trading"
                    self_inner._tlog(
                        f"{prefix} enabled — {mode} {cfg['sizing_amount']}  "
                        f"SL {cfg['sl_pct']}%  lev {cfg['leverage']}x  "
                        f"reverse {'on' if cfg['allow_reverse'] else 'off'}"
                        + (f"  balance=${cfg['paper_balance']:,.0f}"
                           if self_inner._paper_mode else ""))
                except Exception as exc:
                    self_inner._tlog(
                        f"Failed to enable trading: {exc}", "err")

            def _disable_trading(self_inner):
                self_inner._exec_engine = None
                self_inner._trading_en  = False
                self_inner._t_enable_btn.configure(
                    text="Enable", fg_color=_BG3, hover_color="#d5d5d5",
                    text_color=_T2)
                self_inner._tlog("Trading disabled", "warn")

            # ── Kill switch ───────────────────────────────────────────────────

            def _kill_switch(self_inner):
                Path("KILL_SWITCH").touch()
                self_inner._tlog("⚠ KILL SWITCH — KILL_SWITCH file written", "err")
                if self_inner._trading_en:
                    self_inner._disable_trading()

            # ── Data refresh ──────────────────────────────────────────────────

            def _schedule_t_refresh(self_inner):
                self_inner._t_refresh_id = self_inner.after(
                    _REFRESH_MS, self_inner._do_t_refresh)

            def _do_t_refresh(self_inner):
                if not self_inner._connected or self_inner._trade_client is None:
                    ts = datetime.now().strftime("%H:%M:%S")
                    self_inner._t_refresh_lbl.configure(text=f"refresh: {ts}")
                    self_inner._schedule_t_refresh()
                    return

                def _worker():
                    from async_loop import run_sync
                    client = self_inner._trade_client
                    try:
                        # ── Core account data ──────────────────────────────────
                        # Trade client (AsyncBybitClient / PaperBybitClient) is
                        # async; dispatch each call on the shared loop.
                        bal = run_sync(client.get_wallet_balance_usdt())

                        midnight_ms = int(
                            datetime.now(timezone.utc)
                            .replace(hour=0, minute=0, second=0, microsecond=0)
                            .timestamp() * 1000
                        )
                        pnl = run_sync(client.get_closed_pnl(
                            start_time_ms=midnight_ms))

                        pos_res   = run_sync(client.get_positions())
                        positions = pos_res.positions if pos_res.success else []

                        # ── Trailing SL updates ────────────────────────────────
                        trail_syms = set(self_inner._trailing_sl_syms)
                        if trail_syms and self_inner._exec_engine is not None:
                            trail_step = float(
                                self_inner._live_trade_config.get("sl_pct", 1.0)
                            ) / 100.0
                            pos_by_sym = {p.symbol: p for p in positions}
                            for _sym in trail_syms:
                                _pos = pos_by_sym.get(_sym)
                                if _pos is None:
                                    continue
                                _mark = run_sync(client.get_mark_price(_sym))
                                if _mark is None:
                                    continue
                                _hwm = self_inner._trail_sl_hwm.get(_sym)
                                if _pos.side == "Buy":
                                    _new_hwm = max(_hwm, _mark) if _hwm is not None else _mark
                                    _new_sl  = round(_new_hwm * (1.0 - trail_step), 4)
                                    _cur_sl  = _pos.sl_price or 0.0
                                    if _new_sl > _cur_sl:
                                        _ok = self_inner._exec_engine.set_sl(
                                            _sym, _new_sl, source="trail")
                                        if _ok:
                                            self_inner._trail_sl_hwm[_sym] = _new_hwm
                                else:
                                    _new_hwm = min(_hwm, _mark) if _hwm is not None else _mark
                                    _new_sl  = round(_new_hwm * (1.0 + trail_step), 4)
                                    _cur_sl  = _pos.sl_price if _pos.sl_price else float("inf")
                                    if _new_sl < _cur_sl:
                                        _ok = self_inner._exec_engine.set_sl(
                                            _sym, _new_sl, source="trail")
                                        if _ok:
                                            self_inner._trail_sl_hwm[_sym] = _new_hwm

                        store_orders: list[dict] = []
                        if self_inner._trade_store is not None:
                            from order_manager import OrderStatus
                            store_orders = self_inner._trade_store\
                                .get_orders_by_status(
                                    (OrderStatus.OPEN, OrderStatus.SUBMITTED,
                                     OrderStatus.PENDING,
                                     OrderStatus.PARTIALLY_FILLED,
                                     OrderStatus.FILLED, OrderStatus.CANCELLED,
                                     OrderStatus.REJECTED, OrderStatus.ERROR),
                                )[:20]

                        # ── Perp-specific: margin ratio from unified account ───
                        # Only available for live BybitClient (not paper mode)
                        margin_ratio = None
                        if hasattr(client, "_call"):
                            try:
                                raw_bal = client._call(
                                    client._session.get_wallet_balance,
                                    accountType="UNIFIED")
                                acct = raw_bal.get("list", [{}])[0]
                                total_mm = float(
                                    acct.get("totalMaintenanceMargin") or 0)
                                total_eq = float(
                                    acct.get("totalEquity") or 0)
                                if total_eq > 0:
                                    margin_ratio = round(
                                        total_mm / total_eq * 100, 2)
                            except Exception:
                                pass

                        # ── Perp-specific: ticker (mark price + funding) ───────
                        # Only available for live BybitClient (not paper mode)
                        ticker_data: dict = {}
                        if hasattr(client, "_call"):
                            symbol_for_ticker = (
                                positions[0].symbol if positions else "BTCUSDT")
                            try:
                                raw_t = client._call(
                                    client._session.get_tickers,
                                    category="linear",
                                    symbol=symbol_for_ticker)
                                tlist = raw_t.get("list", [])
                                if tlist:
                                    t = tlist[0]
                                    ticker_data = {
                                        "symbol":           symbol_for_ticker,
                                        "mark_price":       float(t.get("markPrice")       or 0),
                                        "funding_rate":     float(t.get("fundingRate")     or 0),
                                        "next_funding_ts":  int(t.get("nextFundingTime")   or 0),
                                    }
                            except Exception:
                                pass

                        # ── Cache under lock ───────────────────────────────────
                        with self_inner._data_lock:
                            self_inner._t_balance        = bal
                            self_inner._t_daily_pnl      = pnl
                            self_inner._t_positions      = positions
                            self_inner._t_orders         = store_orders
                            self_inner._t_last_refresh   = datetime.now()
                            self_inner._t_margin_ratio   = margin_ratio
                            if ticker_data:
                                self_inner._t_mark_price     = ticker_data["mark_price"]
                                self_inner._t_funding_rate   = ticker_data["funding_rate"]
                                self_inner._t_funding_next_ts = ticker_data["next_funding_ts"]
                                self_inner._t_funding_symbol = ticker_data["symbol"]
                            # Liq price: first position's liq_price
                            if positions:
                                self_inner._t_liq_price = positions[0].liq_price or None
                            else:
                                self_inner._t_liq_price = None

                        self_inner.after(0, self_inner._apply_t_refresh)

                    except Exception as exc:
                        self_inner.after(0, self_inner._tlog,
                                         f"Refresh error: {exc}", "err")

                threading.Thread(target=_worker, daemon=True).start()
                self_inner._schedule_t_refresh()

            def _apply_t_refresh(self_inner):
                with self_inner._data_lock:
                    bal          = self_inner._t_balance
                    pnl          = self_inner._t_daily_pnl
                    positions    = list(self_inner._t_positions)
                    orders       = list(self_inner._t_orders)
                    last_ts      = self_inner._t_last_refresh
                    liq_price    = self_inner._t_liq_price
                    mark_price   = self_inner._t_mark_price
                    margin_ratio = self_inner._t_margin_ratio
                    funding_rate = self_inner._t_funding_rate
                    funding_ts   = self_inner._t_funding_next_ts
                    fund_sym     = self_inner._t_funding_symbol

                # ── Stat cards ────────────────────────────────────────────────
                self_inner._st_balance.configure(
                    text=f"${bal:,.2f}" if bal is not None else "—",
                    text_color=_T1)
                if pnl is not None:
                    sign  = "+" if pnl >= 0 else ""
                    self_inner._st_pnl.configure(
                        text=f"{sign}${pnl:.2f}",
                        text_color=_GRN if pnl >= 0 else _RED)
                else:
                    self_inner._st_pnl.configure(text="—", text_color=_T1)
                self_inner._st_positions.configure(
                    text=str(len(positions)), text_color=_T1)
                self_inner._st_orders.configure(
                    text=str(len(orders)), text_color=_T1)

                # ── Perp Risk panel ───────────────────────────────────────────
                self_inner._update_liq_widget(liq_price, mark_price)
                self_inner._update_margin_widget(margin_ratio)
                self_inner._update_funding_widget(funding_rate, funding_ts,
                                                  fund_sym)

                # ── Positions tree ────────────────────────────────────────────
                for row in self_inner._t_pos_tree.get_children():
                    self_inner._t_pos_tree.delete(row)
                for p in positions:
                    lp = p.liq_price or 0.0
                    mp = mark_price or 0.0
                    near_liq = (lp > 0 and mp > 0 and
                                abs(mp - lp) / mp <= _LIQ_WARN_PCT)
                    if near_liq:
                        tag = "liq_warn"
                    else:
                        tag = "profit" if p.unrealised_pnl >= 0 else "loss"
                    tp_s  = f"{p.tp_price:.2f}"  if p.tp_price  else "—"
                    sl_s  = f"{p.sl_price:.2f}"  if p.sl_price  else "—"
                    liq_s = f"{lp:.2f}"          if lp          else "—"
                    self_inner._t_pos_tree.insert(
                        "", "end", tags=(tag,), values=(
                            p.symbol, p.side, str(p.size),
                            f"{p.avg_price:.2f}",
                            f"{p.unrealised_pnl:+.2f}",
                            f"{p.leverage:.0f}x",
                            tp_s, sl_s, liq_s,
                        ))

                # ── Order lifecycle tree ──────────────────────────────────────
                _status_tag = {
                    "PENDING":          "pending",
                    "SUBMITTED":        "submitted",
                    "OPEN":             "open",
                    "PARTIALLY_FILLED": "open",
                    "FILLED":           "filled",
                    "CANCELLING":       "neutral",
                    "CANCELLED":        "neutral",
                    "REJECTED":         "error",
                    "ERROR":            "error",
                }
                for row in self_inner._t_ord_tree.get_children():
                    self_inner._t_ord_tree.delete(row)
                for o in orders:
                    ts_str = (
                        datetime.fromtimestamp(o["created_at"])
                        .strftime("%H:%M:%S")
                        if o.get("created_at") else "—"
                    )
                    st  = o.get("status", "—")
                    tp_o = o.get("tp_price")
                    sl_o = o.get("sl_price")
                    tp_s = f"{float(tp_o):.2f}" if tp_o else "—"
                    sl_s = f"{float(sl_o):.2f}" if sl_o else "—"
                    _sym = o.get("symbol", "—")
                    _note_key  = f"{_sym}_{ts_str}"
                    _note_raw  = self_inner._trade_notes.get(_note_key, "")
                    _note_disp = ((_note_raw[:16] + "…")
                                  if len(_note_raw) > 16 else _note_raw)
                    self_inner._t_ord_tree.insert(
                        "", "end",
                        tags=(_status_tag.get(st, "neutral"),),
                        values=(
                            _sym,
                            o.get("side",       "—"),
                            o.get("order_type", "—"),
                            str(o.get("qty",    "—")),
                            tp_s, sl_s, st, ts_str, _note_disp,
                        ))

                if last_ts:
                    self_inner._t_refresh_lbl.configure(
                        text=f"refresh: {last_ts.strftime('%H:%M:%S')}")

                self_inner._update_risk_exposure()

            # ── Perp Risk widget updaters ─────────────────────────────────────

            def _update_liq_widget(self_inner,
                                   liq_price: Optional[float],
                                   mark_price: Optional[float]):
                if liq_price is None or liq_price == 0:
                    self_inner._liq_price_lbl.configure(
                        text="—", text_color=_T1)
                    self_inner._liq_proximity_lbl.configure(
                        text="", text_color=_T3)
                    return

                liq_txt = f"{liq_price:,.2f}"
                if mark_price and mark_price > 0:
                    pct = abs(mark_price - liq_price) / mark_price * 100
                    if pct <= _LIQ_WARN_PCT * 100:
                        color = _RED
                        prox  = f"⚠ {pct:.1f}% away!"
                    elif pct <= 10:
                        color = _YLW
                        prox  = f"{pct:.1f}% away"
                    else:
                        color = _T1
                        prox  = f"{pct:.1f}% away"
                else:
                    color = _T1
                    prox  = ""

                self_inner._liq_price_lbl.configure(
                    text=liq_txt, text_color=color)
                self_inner._liq_proximity_lbl.configure(
                    text=prox, text_color=color)

            def _update_margin_widget(self_inner, margin_ratio: Optional[float]):
                if margin_ratio is None:
                    self_inner._margin_bar.set(0)
                    self_inner._margin_pct_lbl.configure(
                        text="—", text_color=_T3)
                    return

                ratio = max(0.0, min(100.0, margin_ratio))
                self_inner._margin_bar.set(ratio / 100.0)

                if ratio < 30:
                    bar_color = _GRN
                elif ratio < 60:
                    bar_color = _YLW
                else:
                    bar_color = _RED

                self_inner._margin_bar.configure(progress_color=bar_color)
                self_inner._margin_pct_lbl.configure(
                    text=f"{ratio:.1f}%", text_color=bar_color)

            def _update_funding_widget(self_inner,
                                       rate: Optional[float],
                                       next_ts: Optional[int],
                                       symbol: str):
                if rate is None:
                    self_inner._funding_rate_lbl.configure(
                        text="—", text_color=_T1)
                    self_inner._funding_countdown_lbl.configure(
                        text="next: —", text_color=_T3)
                    return

                pct = rate * 100
                r_color = _RED if pct > 0 else _GRN
                self_inner._funding_rate_lbl.configure(
                    text=f"{pct:+.4f}%", text_color=r_color)

                if next_ts and next_ts > 0:
                    secs_left = (next_ts / 1000) - time.time()
                    if secs_left > 0:
                        h = int(secs_left // 3600)
                        m = int((secs_left % 3600) // 60)
                        s = int(secs_left % 60)
                        countdown = (f"{h}:{m:02d}:{s:02d}"
                                     if h else f"{m:02d}:{s:02d}")
                        sym_pfx = f"{symbol}  " if symbol else ""
                        self_inner._funding_countdown_lbl.configure(
                            text=f"{sym_pfx}next: {countdown}",
                            text_color=_T3)
                    else:
                        self_inner._funding_countdown_lbl.configure(
                            text="next: settling…", text_color=_YLW)
                else:
                    self_inner._funding_countdown_lbl.configure(
                        text="next: —", text_color=_T3)

            def _reset_perp_risk_widgets(self_inner):
                self_inner._liq_price_lbl.configure(text="—", text_color=_T1)
                self_inner._liq_proximity_lbl.configure(text="", text_color=_T3)
                self_inner._margin_bar.set(0)
                self_inner._margin_pct_lbl.configure(text="—", text_color=_T3)
                self_inner._funding_rate_lbl.configure(text="—", text_color=_T1)
                self_inner._funding_countdown_lbl.configure(
                    text="next: —", text_color=_T3)

            # ── Thread-safe push API (callable from engine.py / workers) ─────

            def push_perp_risk(self_inner,
                               liq_price: Optional[float],
                               mark_price: Optional[float],
                               margin_ratio: Optional[float]) -> None:
                """Called from any thread to update the Risk panel immediately."""
                with self_inner._data_lock:
                    self_inner._t_liq_price    = liq_price
                    self_inner._t_mark_price   = mark_price
                    self_inner._t_margin_ratio = margin_ratio
                self_inner.after(0, self_inner._update_liq_widget,
                                 liq_price, mark_price)
                self_inner.after(0, self_inner._update_margin_widget,
                                 margin_ratio)

            def push_funding_info(self_inner,
                                  rate: Optional[float],
                                  next_ts: Optional[int],
                                  symbol: str = "") -> None:
                """Called from any thread to update the Funding widget."""
                with self_inner._data_lock:
                    self_inner._t_funding_rate     = rate
                    self_inner._t_funding_next_ts  = next_ts
                    self_inner._t_funding_symbol   = symbol
                self_inner.after(0, self_inner._update_funding_widget,
                                 rate, next_ts, symbol)

            def push_signal_result(self_inner, result) -> None:
                """
                Route an EngineResult to the execution log.  Thread-safe: must
                only be called via self.after(0, self.push_signal_result, result).

                EngineResult.action values:
                  opened / reversed / closed → green banner
                  rejected                   → red [REJECTED] banner
                  pending                    → dim warning
                  error                      → red error
                  nothing                    → silent (no log spam)
                """
                action = getattr(result, "action", "")
                symbol = getattr(result, "symbol", "")
                reason = getattr(result, "reason", "")
                signal = getattr(result, "signal", "")

                ts = datetime.now().strftime("%H:%M:%S")

                if action == "nothing":
                    return

                # Update Signal Status panel for any non-nothing result
                if symbol and signal:
                    _sig_norm = ("BULL" if signal in ("BULL", "BUY", "LONG")
                                 else "BEAR" if signal in ("BEAR", "SELL", "SHORT")
                                 else "FLAT")
                    _score = float(getattr(result, "mtf_score", 0.0) or 0.0)
                    self_inner._update_signal_widget(
                        symbol, _sig_norm, _score, ts)

                # Record closed trade in session stats
                if action == "closed":
                    _pnl = (getattr(result, "pnl", None)
                            or getattr(result, "realized_pnl", None))
                    if _pnl is not None:
                        try:
                            self_inner._record_session_trade(float(_pnl))
                        except Exception:
                            pass

                if action in ("opened", "reversed", "closed"):
                    msg = (f"[{action.upper()}] {symbol}  {signal}"
                           f"  →  {reason}" if reason else
                           f"[{action.upper()}] {symbol}  {signal}")
                    self_inner._tlog_tagged(ts, msg, action)

                elif action == "rejected":
                    # High-visibility veto banner
                    banner = f"{'─'*50}"
                    self_inner._tlog_tagged(ts, banner, "rejected")
                    self_inner._tlog_tagged(
                        ts,
                        f"[REJECTED]  {symbol}  {signal}",
                        "rejected")
                    self_inner._tlog_tagged(
                        ts,
                        f"  Risk Gate: {reason}",
                        "rejected")
                    self_inner._tlog_tagged(ts, banner, "rejected")

                elif action == "pending":
                    self_inner._tlog_tagged(
                        ts,
                        f"[PENDING]  {symbol}  {signal}  — {reason}",
                        "pending_")

                elif action == "error":
                    self_inner._tlog_tagged(
                        ts,
                        f"[ERROR]  {symbol}  {signal}  — {reason}",
                        "err")

            # ── Log helpers ───────────────────────────────────────────────────

            def _tlog(self_inner, msg: str, level: str = "info"):
                ts  = datetime.now().strftime("%H:%M:%S")
                tag = {"info": "info", "warn": "warn",
                       "err": "err"}.get(level, "info")
                try:
                    self_inner._exec_log.configure(state="normal")
                    self_inner._exec_log._textbox.insert(
                        "end", f"{ts}  {msg}\n", tag)
                    self_inner._exec_log._textbox.see("end")
                    self_inner._exec_log.configure(state="disabled")
                except Exception:
                    pass

            def _tlog_tagged(self_inner, ts: str, msg: str, tag: str):
                """Insert a pre-formatted line with a specific colour tag."""
                try:
                    self_inner._exec_log.configure(state="normal")
                    self_inner._exec_log._textbox.insert(
                        "end", f"{ts}  {msg}\n", tag)
                    self_inner._exec_log._textbox.see("end")
                    self_inner._exec_log.configure(state="disabled")
                except Exception:
                    pass

            def _clear_exec_log(self_inner):
                try:
                    self_inner._exec_log.configure(state="normal")
                    self_inner._exec_log.delete("1.0", "end")
                    self_inner._exec_log.configure(state="disabled")
                except Exception:
                    pass

            # ── Close position ────────────────────────────────────────────────

            def _close_t_position(self_inner):
                """Close the position selected in the Trading tab positions tree."""
                sel = self_inner._t_pos_tree.selection()
                if not sel:
                    self_inner._tlog("Επιλέξτε θέση πρώτα (κλικ σε γραμμή)", "warn")
                    return
                vals = self_inner._t_pos_tree.item(sel[0], "values")
                # columns: ("Symbol", "Side", "Size", "Entry", "Unrl PnL", ...)
                if not vals:
                    return
                symbol = str(vals[0]).strip()
                if not symbol:
                    return

                engine = self_inner._exec_engine
                if engine is None:
                    self_inner._tlog("Trading δεν είναι ενεργοποιημένο", "warn")
                    return

                self_inner._t_close_pos_btn.configure(
                    state="disabled", text="⏳")
                self_inner._tlog(f"Closing {symbol}…")

                def _worker():
                    try:
                        result = engine.close(symbol, source="manual:trading")
                    except Exception as exc:
                        logger.error("_close_t_position %s: %s", symbol, exc)
                        result = None
                    self_inner.after(0, _done, result)

                def _done(result):
                    self_inner._t_close_pos_btn.configure(
                        state="normal", text="🔴 Close")
                    if result is not None:
                        self_inner.push_signal_result(result)

                threading.Thread(target=_worker, daemon=True).start()

            # ── Lifecycle ─────────────────────────────────────────────────────

            def _on_closing(self_inner):
                if self_inner._t_refresh_id is not None:
                    try:
                        self_inner.after_cancel(self_inner._t_refresh_id)
                    except Exception:
                        pass

                if self_inner._exec_log_handler:
                    for _nm in ("bybit_client", "execution_engine",
                                "signal_consumer", "order_manager",
                                "risk_manager", "live_bridge",
                                "state_store", "QuantBot.LiveTrading"):
                        logging.getLogger(_nm).removeHandler(
                            self_inner._exec_log_handler)

                self_inner._exec_engine = None

                if self_inner._trade_store:
                    try:
                        self_inner._trade_store.close()
                    except Exception:
                        pass

                super()._on_closing()

        return _LiveApp()
