from __future__ import annotations

import json
import logging
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import customtkinter as ctk
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from analytics.portfolio_schema import Portfolio, _parse_date
from analytics.risk_engine import (
    MarketHistoryCache,
    RiskEngine,
    RiskReport,
    export_risk_report,
)
from analytics.risk_history import RiskHistoryEngine, RiskHistoryReport
from analytics.scenario_engine import ScenarioEngine, ScenarioResult
from analytics.volatility_engine import (
    HV_COLORS,
    HV_WINDOWS,
    IV_RANK_HIGH,
    IV_RANK_LOW,
    IVReport,
    VolatilityEngine,
)
from connectors.base_connector import BaseConnector
from connectors.ibkr_connector import IBKRConnector
from connectors.yfinance_connector import YFinanceConnector

logger = logging.getLogger("QuantBot.PortfolioRiskTab")

# Palette — matches ui_builder.py
_BG0 = "#f0f0f0"
_BG1 = "#ffffff"
_BG2 = "#f7f7f7"
_BG3 = "#e5e5e5"
_T1  = "#111111"
_T2  = "#444444"
_T3  = "#888888"
_GRN = "#28a745"
_RED = "#dc3545"
_AMBER_BG = "#fff3cd"   # DTE ≤ 14 row tint
_RED_BG   = "#f8d7da"   # DTE ≤ 7 row tint (gamma-urgency)
_WARN     = "#b35900"   # scope/selection notice text (amber on light bg)

_FONT_H  = ("Arial", 12, "bold")
_FONT_B  = ("Arial", 11, "bold")
_FONT_N  = ("Arial", 11)
_FONT_SM = ("Arial", 10)

class _Tooltip:
    """Lightweight hover tooltip for any tk/ctk widget (pure UI affordance — no
    logic). Shows `text` in a borderless toplevel while the pointer is over the
    widget."""

    def __init__(self, widget: ctk.CTkBaseClass, text: str) -> None:
        self._widget = widget
        self._text = text
        self._tip: Optional[ctk.CTkToplevel] = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def _show(self, _event=None) -> None:
        if self._tip is not None:
            return
        x = self._widget.winfo_rootx() + 16
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 6
        self._tip = ctk.CTkToplevel(self._widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        self._tip.attributes("-topmost", True)
        ctk.CTkLabel(
            self._tip, text=self._text, font=_FONT_SM, text_color=_T1,
            fg_color=_AMBER_BG, corner_radius=4,
        ).pack(padx=8, pady=4)

    def _hide(self, _event=None) -> None:
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


def _dte_tint(dte: int) -> Optional[str]:
    """Gamma-urgency row tint by days-to-expiry (§2.5): red ≤ 7, amber ≤ 14."""
    if dte <= 7:
        return _RED_BG
    if dte <= 14:
        return _AMBER_BG
    return None


def _greek_limit_breaches(
    limits: dict, net_delta: float, total_theta: float
) -> tuple[bool, bool]:
    """(delta_breach, theta_breach) vs configured caps (§2.6). Absent key = no cap.
    theta is a *floor* (long options decay negative), delta an absolute cap."""
    delta_breach = "max_abs_net_delta" in limits and abs(net_delta) > limits["max_abs_net_delta"]
    theta_breach = "min_total_theta" in limits and total_theta < limits["min_total_theta"]
    return delta_breach, theta_breach


_STOCK_COLS  = ["", "Ticker", "Type", "Shares", "Avg Cost", "Price", "P&L $", "P&L %", "Weight", "Beta"]
# Δ/Γ are per-share; Θ/V are position-dollar scaled (see greeks_engine convention).
_OPTION_COLS = ["", "Ticker", "Type", "Strike", "Expiry", "DTE", "Contracts", "Avg Prem", "Curr Prem", "P&L $", "Δ (sh)", "Θ ($)", "V ($)", "IV"]




class PortfolioRiskTab(ctk.CTkFrame):

    def __init__(self, parent: ctk.CTkBaseClass, **kwargs) -> None:
        super().__init__(parent, fg_color=_BG0, **kwargs)

        self._connector: BaseConnector = YFinanceConnector()
        self._risk_engine     = RiskEngine()
        self._history_engine  = RiskHistoryEngine()
        self._scenario_engine = ScenarioEngine()
        self._vol_engine      = VolatilityEngine()
        self._report:         Optional[RiskReport]        = None
        self._full_report:    Optional[RiskReport]        = None
        self._history_report: Optional[RiskHistoryReport] = None
        self._iv_report:      Optional[IVReport]          = None
        self._loading = False

        # Position selection state — populated on each Refresh
        self._last_portfolio:   Optional[Portfolio] = None
        self._last_market_data: dict = {}
        self._last_cache: Optional[MarketHistoryCache] = None
        self._pos_vars: dict[str, ctk.BooleanVar] = {}
        self._group_collapsed: dict[str, bool] = {}
        self._risk_limits: dict = self._load_risk_limits()

        # Add-position before/after panel state (workflow #2). _pending_add holds
        # the pre-add risk snapshot until the post-add refresh lands.
        self._pending_add: Optional[dict] = None
        self._cmp_panel: Optional[ctk.CTkFrame] = None
        self._cmp_after_id: Optional[str] = None

        self._build_top_bar()
        self._build_workflow_banner()
        # Slot for the post-add comparison panel: below the workflow banner,
        # above the positions table. Empty (≈0 height) until a panel is shown.
        self._cmp_host = ctk.CTkFrame(self, fg_color="transparent")
        self._cmp_host.pack(fill="x", padx=0, pady=0)
        self._build_positions_table()
        self._build_risk_panels()

    # ── Risk Limits Config ──────────────────────────────────────────────────────

    def _load_risk_limits(self) -> dict:
        """Load optional Greek caps from portfolios/risk_limits.json (§2.6).

        Missing file / parse error → no limits (feature simply inert)."""
        path = Path(__file__).resolve().parents[2] / "portfolios" / "risk_limits.json"
        try:
            with open(path, encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError) as exc:
            logger.warning("Could not load risk_limits.json: %s", exc)
            return {}
        return {k: v for k, v in raw.items() if not k.startswith("_") and v is not None}

    # ── Top Bar ───────────────────────────────────────────────────────────────

    def _build_top_bar(self) -> None:
        bar = ctk.CTkFrame(self, fg_color=_BG1, corner_radius=0)
        bar.pack(fill="x", padx=0, pady=(0, 4))

        self._source_btn = ctk.CTkSegmentedButton(
            bar,
            values=["Paper (yfinance)", "Live (IBKR)"],
            command=self._on_source_change,
            fg_color=_BG3,
            selected_color="#1f6feb",          # blue — clearly the active segment
            selected_hover_color="#1a5fd0",
            unselected_color="#444444",         # dark grey — inactive segment
            unselected_hover_color="#333333",
            text_color="#ffffff",               # white reads on both backgrounds
            font=_FONT_B,
        )
        self._source_btn.set("Paper (yfinance)")
        self._source_btn.pack(side="left", padx=12, pady=8)

        ctk.CTkButton(
            bar,
            text="Refresh",
            command=self._on_refresh,
            width=80,
            fg_color=_BG3,
            hover_color="#d5d5d5",
            text_color=_T1,
            font=_FONT_B,
            corner_radius=5,
        ).pack(side="left", padx=(0, 12), pady=8)

        self._lbl_updated = ctk.CTkLabel(
            bar, text="Last updated: —", font=_FONT_SM, text_color=_T3
        )
        self._lbl_updated.pack(side="left", padx=(0, 20), pady=8)

        self._lbl_total_val = ctk.CTkLabel(bar, text="Total: —", font=_FONT_B, text_color=_T1)
        self._lbl_pnl       = ctk.CTkLabel(bar, text="P&L: —",   font=_FONT_B, text_color=_T1)
        self._lbl_delta     = ctk.CTkLabel(bar, text="ΔNet: —",  font=_FONT_B, text_color=_T1)
        self._lbl_theta     = ctk.CTkLabel(bar, text="Θ/day: —", font=_FONT_B, text_color=_T1)

        for lbl in (self._lbl_total_val, self._lbl_pnl, self._lbl_delta, self._lbl_theta):
            lbl.pack(side="left", padx=10, pady=8)

        self._add_btn = ctk.CTkButton(
            bar,
            text="＋ Add Position",
            command=self._on_add_position_clicked,
            width=120,
            fg_color=_GRN,
            hover_color="#2e7d32",
            text_color="#ffffff",
            font=_FONT_B,
            corner_radius=5,
        )
        self._add_btn.pack(side="right", padx=12, pady=8)

        # Expands the inline risk-analysis section (Greeks / Metrics / Scenario / …).
        ctk.CTkButton(
            bar,
            text="📊 Risk Analysis",
            command=self._expand_risk_section,
            width=130,
            fg_color="#1f6feb",
            hover_color="#1a5fd0",
            text_color="#ffffff",
            font=_FONT_B,
            corner_radius=5,
        ).pack(side="right", padx=(0, 4), pady=8)

    # ── Workflow Banner ───────────────────────────────────────────────────────

    def _build_workflow_banner(self) -> None:
        # Sticky guidance strip — always visible above the positions table.
        banner = ctk.CTkFrame(self, fg_color=_BG3, corner_radius=6)
        banner.pack(fill="x", padx=8, pady=(0, 4))
        ctk.CTkLabel(
            banner,
            text="①  Refresh   →   ②  Risk Analysis   →   ③  Επέλεξε καρτέλα",
            font=_FONT_B, text_color=_T1,
        ).pack(side="left", padx=12, pady=6)

    # ── Positions Table ───────────────────────────────────────────────────────

    def _build_positions_table(self) -> None:
        # Top half of the tab. expand=True means it reclaims the full height
        # whenever the lower risk-analysis section is collapsed.
        frame = ctk.CTkFrame(self, fg_color=_BG1, corner_radius=6)
        frame.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        title_bar = ctk.CTkFrame(frame, fg_color="transparent")
        title_bar.pack(fill="x", padx=12, pady=(8, 2))

        ctk.CTkLabel(
            title_bar, text="Positions", font=_FONT_H, text_color=_T1
        ).pack(side="left")

        ctk.CTkButton(
            title_bar, text="Deselect All", width=90, height=22,
            fg_color=_BG3, hover_color="#cccccc", text_color=_T2, font=_FONT_SM,
            corner_radius=4, command=self._on_deselect_all,
        ).pack(side="right", padx=(4, 0))
        select_all_btn = ctk.CTkButton(
            title_bar, text="Select All", width=80, height=22,
            fg_color=_BG3, hover_color="#cccccc", text_color=_T2, font=_FONT_SM,
            corner_radius=4, command=self._on_select_all,
        )
        select_all_btn.pack(side="right", padx=(4, 0))
        _Tooltip(select_all_btn, "Δεν επηρεάζει τα tabs Volatility & History")
        ctk.CTkLabel(
            title_bar, text="Metrics filter:", font=_FONT_SM, text_color=_T3
        ).pack(side="right", padx=(0, 4))

        # DTE color legend (mirrors _dte_tint row tints).
        legend = ctk.CTkFrame(frame, fg_color="transparent")
        legend.pack(fill="x", padx=12, pady=(0, 2))
        ctk.CTkLabel(
            legend, text="🔴 DTE ≤ 7 ημέρες     🟠 DTE ≤ 14 ημέρες",
            font=_FONT_SM, text_color=_T2,
        ).pack(side="left")

        self._positions_scroll = ctk.CTkScrollableFrame(
            frame, fg_color=_BG2, height=200
        )
        self._positions_scroll.configure(fg_color=_BG2)
        self._positions_scroll.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def _render_positions(self, report: RiskReport) -> None:
        for w in self._positions_scroll.winfo_children():
            w.destroy()

        # Flat fallback: pure stock list (no options to group with).
        if not report.option_rows:
            if report.stock_rows:
                self._render_header(self._positions_scroll, _STOCK_COLS)
                for srow in report.stock_rows:
                    pk, values, colors = self._stock_row_view(srow)
                    self._render_pos_row(self._positions_scroll, pk, values, colors)
            return

        self._render_grouped(report)

    def _stock_row_view(self, row) -> tuple[str, list[str], list[str]]:
        pnl = row.unrealized_pnl
        pnl_pct = row.unrealized_pnl_pct
        pnl_color = _GRN if pnl and pnl >= 0 else _RED
        values = [
            row.ticker,
            row.position_type.upper(),
            f"{row.shares:.0f}",
            f"${row.avg_cost:.2f}",
            f"${row.current_price:.2f}" if row.current_price else "—",
            f"${pnl:.2f}" if pnl is not None else "—",
            f"{pnl_pct:.1f}%" if pnl_pct is not None else "—",
            f"{row.weight_pct:.1f}%",
            f"{row.beta:.2f}" if row.beta is not None else "—",
        ]
        colors = [_T1] * len(values)
        colors[4] = colors[5] = pnl_color
        return f"{row.ticker}::{row.position_type}", values, colors

    def _option_row_view(self, row) -> tuple[str, list[str], list[str], Optional[str]]:
        pnl = row.unrealized_pnl
        pnl_color = _GRN if pnl and pnl >= 0 else _RED
        dte = (row.expiry - date.today()).days
        row_bg = _dte_tint(dte)
        values = [
            row.ticker,
            row.option_type.upper(),
            f"${row.strike:.0f}",
            str(row.expiry),
            str(dte),
            str(row.contracts),
            f"${row.avg_cost:.2f}",
            f"${row.current_premium:.2f}" if row.current_premium is not None else "—",
            f"${pnl:.2f}" if pnl is not None else "—",
            f"{row.delta:.3f}" if row.delta is not None else "—",
            f"${row.theta:.2f}" if row.theta is not None else "—",
            f"${row.vega:.2f}" if row.vega is not None else "—",
            f"{row.iv:.1%}" if row.iv is not None else "—",
        ]
        colors = [_T1] * len(values)
        colors[8] = pnl_color
        return f"{row.ticker}::option", values, colors, row_bg

    def _render_grouped(self, report: RiskReport) -> None:
        groups: dict[str, dict] = {}
        for srow in report.stock_rows:
            groups.setdefault(srow.ticker.upper(), {"stock": None, "options": []})["stock"] = srow
        for orow in report.option_rows:
            groups.setdefault(orow.ticker.upper(), {"stock": None, "options": []})["options"].append(orow)

        for ticker in sorted(groups):
            g = groups[ticker]
            stock = g["stock"]
            opts = g["options"]

            mv = (stock.market_value or 0.0 if stock else 0.0) + sum(
                o.market_value or 0.0 for o in opts
            )
            pnl = (stock.unrealized_pnl or 0.0 if stock else 0.0) + sum(
                o.unrealized_pnl or 0.0 for o in opts
            )
            # Group delta: stock shares (Δ 1/share) + option position deltas.
            delta = (stock.shares if stock else 0.0) + sum(
                (o.delta or 0.0) * o.contracts * 100 for o in opts
            )

            member_keys = []
            if stock:
                member_keys.append(f"{stock.ticker}::{stock.position_type}")
            member_keys += [f"{o.ticker}::option" for o in opts]

            self._render_group_header(ticker, mv, pnl, delta, member_keys)

            if self._group_collapsed.get(ticker, False):
                continue
            if stock:
                self._render_header(self._positions_scroll, _STOCK_COLS)
                pk, values, colors = self._stock_row_view(stock)
                self._render_pos_row(self._positions_scroll, pk, values, colors)
            if opts:
                self._render_header(self._positions_scroll, _OPTION_COLS)
                for orow in opts:
                    pk, values, colors, row_bg = self._option_row_view(orow)
                    self._render_pos_row(self._positions_scroll, pk, values, colors, row_bg=row_bg)

    def _render_group_header(
        self, ticker: str, mv: float, pnl: float, delta: float, member_keys: list[str]
    ) -> None:
        collapsed = self._group_collapsed.get(ticker, False)
        bar = ctk.CTkFrame(self._positions_scroll, fg_color=_BG3, corner_radius=4)
        bar.pack(fill="x", padx=4, pady=(6, 0))

        ctk.CTkButton(
            bar, text="▶" if collapsed else "▼", width=24, height=22,
            fg_color=_BG3, hover_color="#cccccc", text_color=_T1, font=_FONT_B,
            corner_radius=4, command=lambda t=ticker: self._on_group_toggle(t),
        ).pack(side="left", padx=(4, 0), pady=2)

        all_selected = bool(member_keys) and all(
            self._pos_vars[k].get() for k in member_keys if k in self._pos_vars
        )
        grp_var = ctk.BooleanVar(value=all_selected)
        ctk.CTkCheckBox(
            bar, text="", variable=grp_var, width=24,
            checkbox_width=16, checkbox_height=16,
            fg_color=_T1, hover_color=_T2, border_color=_BG1,
            command=lambda t=ticker, v=grp_var: self._on_group_select(t, v),
        ).pack(side="left", padx=(2, 6), pady=2)

        pnl_color = _GRN if pnl >= 0 else _RED
        for text, color, width in [
            (ticker, _T1, 64),
            (f"MV ${mv:,.0f}", _T2, 110),
            (f"P&L ${pnl:+,.0f}", pnl_color, 120),
            (f"Δ {delta:,.0f}", _T2, 90),
        ]:
            ctk.CTkLabel(
                bar, text=text, font=_FONT_B, text_color=color, anchor="w", width=width
            ).pack(side="left", padx=6, pady=2)

    def _on_group_toggle(self, ticker: str) -> None:
        self._group_collapsed[ticker] = not self._group_collapsed.get(ticker, False)
        if self._full_report is not None:
            self._render_positions(self._full_report)

    def _on_group_select(self, ticker: str, var: ctk.BooleanVar) -> None:
        target = var.get()
        for k in self._pos_vars:
            if k.split("::")[0].upper() == ticker:
                self._pos_vars[k].set(target)
        self._on_position_toggle()

    def _render_header(self, parent: ctk.CTkScrollableFrame, cols: list[str]) -> None:
        hdr = ctk.CTkFrame(parent, fg_color=_BG3, corner_radius=4)
        hdr.pack(fill="x", padx=4, pady=(4, 0))
        for i, col in enumerate(cols):
            if i == 0:
                # Narrow placeholder aligns with the checkbox column
                ctk.CTkLabel(
                    hdr, text=col, font=_FONT_SM, text_color=_T2, anchor="w", width=28
                ).pack(side="left", padx=(4, 0), pady=4)
            else:
                ctk.CTkLabel(
                    hdr, text=col, font=_FONT_SM, text_color=_T2, anchor="w"
                ).pack(side="left", padx=8, pady=4, expand=True)

    def _render_pos_row(
        self,
        parent: ctk.CTkScrollableFrame,
        pos_key: str,
        values: list[str],
        colors: list[str],
        row_bg: Optional[str] = None,
    ) -> None:
        if pos_key not in self._pos_vars:
            self._pos_vars[pos_key] = ctk.BooleanVar(value=True)

        row = ctk.CTkFrame(parent, fg_color=row_bg or _BG1, corner_radius=0)
        row.pack(fill="x", padx=4, pady=1)

        ctk.CTkCheckBox(
            row,
            text="",
            variable=self._pos_vars[pos_key],
            command=self._on_position_toggle,
            width=28,
            checkbox_width=16,
            checkbox_height=16,
            fg_color=_T1,
            hover_color=_T2,
            border_color=_BG3,
        ).pack(side="left", padx=(4, 0), pady=3)

        for val, color in zip(values, colors):
            ctk.CTkLabel(
                row, text=val, font=_FONT_SM, text_color=color, anchor="w"
            ).pack(side="left", padx=8, pady=3, expand=True)

    def _render_data_row(
        self, parent: ctk.CTkScrollableFrame, values: list[str], colors: list[str]
    ) -> None:
        row = ctk.CTkFrame(parent, fg_color=_BG1, corner_radius=0)
        row.pack(fill="x", padx=4, pady=1)
        for val, color in zip(values, colors):
            ctk.CTkLabel(
                row, text=val, font=_FONT_SM, text_color=color, anchor="w"
            ).pack(side="left", padx=8, pady=3, expand=True)

    # ── Risk Panels ───────────────────────────────────────────────────────────

    def _build_risk_panels(self) -> None:
        # Risk analysis is docked in the lower half of this tab as a collapsible
        # section (was a standalone Toplevel). Header bar is always visible; the
        # body (the 6-tab analysis view) is packed/forgotten by the toggle.

        # ── Header bar — always visible ───────────────────────────────────────
        self._risk_header = ctk.CTkFrame(self, fg_color=_BG1, corner_radius=6)
        self._risk_header.pack(fill="x", padx=8, pady=(4, 0))

        self._risk_toggle_btn = ctk.CTkButton(
            self._risk_header, text="▶ Risk Analysis", width=160, anchor="w",
            fg_color=_BG3, hover_color="#d5d5d5", text_color=_T1,
            font=_FONT_B, corner_radius=5, command=self._toggle_risk_section,
        )
        self._risk_toggle_btn.pack(side="left", padx=8, pady=6)

        # Shown only when the section is expanded before any Refresh (empty/
        # unloaded portfolio). Packed lazily in _expand_risk_section.
        self._risk_warn_banner = ctk.CTkFrame(
            self._risk_header, fg_color=_RED_BG, corner_radius=6
        )
        ctk.CTkLabel(
            self._risk_warn_banner, text="⚠ Κάνε Refresh πρώτα",
            font=_FONT_B, text_color=_T1,
        ).pack(side="left", padx=12, pady=4)
        ctk.CTkButton(
            self._risk_warn_banner, text="Refresh", width=90,
            fg_color=_GRN, hover_color="#2e7d32", text_color="#ffffff",
            font=_FONT_B, corner_radius=5, command=self._on_refresh,
        ).pack(side="left", padx=(0, 12), pady=4)

        # ── Body — lower half, packed/forgotten by the toggle ─────────────────
        # Render-on-demand: while collapsed, refreshes only flag the section
        # dirty; the heavy panels (matplotlib history/vol/correlation) are drawn
        # lazily when it's next expanded.
        self._risk_body = ctk.CTkFrame(self, fg_color=_BG1, corner_radius=6)
        self._risk_expanded = False
        self._risk_dirty = False

        self._risk_tabs = ctk.CTkTabview(
            self._risk_body,
            fg_color=_BG1,
            segmented_button_fg_color=_BG1,
            segmented_button_selected_color=_BG3,
            segmented_button_selected_hover_color="#d5d5d5",
            segmented_button_unselected_color=_BG1,
            text_color=_T2,
            command=self._on_risk_tab_change,
        )
        self._risk_tabs.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self._tab_greeks   = self._risk_tabs.add("Greeks")
        self._tab_metrics  = self._risk_tabs.add("Risk Metrics")
        self._tab_corr     = self._risk_tabs.add("Correlation")
        self._tab_scenario = self._risk_tabs.add("Scenario")
        self._tab_vol      = self._risk_tabs.add("Volatility")
        self._tab_history  = self._risk_tabs.add("History")

        # Remembered across Refresh so re-rendering never yanks the user's tab.
        self._active_risk_tab = "Greeks"
        self._risk_tabs.set(self._active_risk_tab)

        self._greeks_scroll = ctk.CTkScrollableFrame(
            self._tab_greeks, fg_color=_BG2
        )
        self._greeks_scroll.pack(fill="both", expand=True, padx=4, pady=4)

        # Export toolbar — persistent (sits above the cleared-on-render frame).
        metrics_bar = ctk.CTkFrame(self._tab_metrics, fg_color=_BG1, corner_radius=0)
        metrics_bar.pack(fill="x", padx=4, pady=(4, 0))
        ctk.CTkButton(
            metrics_bar, text="Export CSV", width=100, height=24,
            fg_color=_BG3, hover_color="#cccccc", text_color=_T2,
            font=_FONT_SM, corner_radius=4, command=self._on_export_risk,
        ).pack(side="right", padx=8, pady=4)
        self._metrics_export_lbl = ctk.CTkLabel(
            metrics_bar, text="", font=_FONT_SM, text_color=_T3
        )
        self._metrics_export_lbl.pack(side="right", padx=4)

        self._metrics_frame = ctk.CTkScrollableFrame(
            self._tab_metrics, fg_color=_BG2
        )
        self._metrics_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self._corr_frame = ctk.CTkFrame(self._tab_corr, fg_color=_BG2)
        self._corr_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self._build_scenario_tab()
        self._build_volatility_tab()
        self._build_history_tab()

    # ── Risk Section Toggle ────────────────────────────────────────────────────

    def _on_risk_tab_change(self, *_args) -> None:
        """Remember the active analysis tab (CTkTabview fires this on switch)."""
        self._active_risk_tab = self._risk_tabs.get()

    def _toggle_risk_section(self) -> None:
        if self._risk_expanded:
            self._collapse_risk_section()
        else:
            self._expand_risk_section()

    def _expand_risk_section(self) -> None:
        """Reveal the analysis tabview (lower half), drawing any deferred update
        first so it appears already-populated. Idempotent."""
        self._risk_expanded = True
        self._risk_toggle_btn.configure(text="▼ Risk Analysis")
        # No Refresh yet → prompt for one in the header; otherwise hide the banner.
        if self._last_portfolio is None:
            self._risk_warn_banner.pack(side="right", padx=8, pady=4)
        else:
            self._risk_warn_banner.pack_forget()
        self._risk_body.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        if self._risk_dirty:
            self._sync_risk_section()
        # Restore whichever analysis tab was last open.
        self._risk_tabs.set(self._active_risk_tab)

    def _collapse_risk_section(self) -> None:
        """Hide the tabview without destroying its widgets — the positions table
        reclaims the full height."""
        self._risk_expanded = False
        self._risk_toggle_btn.configure(text="▶ Risk Analysis")
        self._risk_warn_banner.pack_forget()
        self._risk_body.pack_forget()

    def _sync_risk_section(self) -> None:
        """Render the full risk-section contents from the current reports. Called
        when the section becomes visible, or directly when it's already open."""
        if self._report is not None:
            self._render_risk_panels(self._report)
        elif self._last_portfolio is not None:
            # A refresh happened but the current selection is empty.
            self._render_empty_selection()
        self._render_volatility()
        period = self._hist_period_btn.get()
        window = int(self._hist_window_btn.get().replace("d", ""))
        self._render_history(period, window)
        self._update_scope_notices()
        # Re-rendering panel contents never touches tab selection, but assert the
        # remembered tab so a Refresh always lands the user where they left off.
        self._risk_tabs.set(self._active_risk_tab)
        self._risk_dirty = False

    def _render_risk_panels(self, report: RiskReport) -> None:
        self._render_greeks(report)
        self._render_metrics(report)
        self._render_correlation(report)

    def _render_greeks(self, report: RiskReport) -> None:
        for w in self._greeks_scroll.winfo_children():
            w.destroy()

        pg = report.portfolio_greeks
        if pg is None or not pg.positions:
            ctk.CTkLabel(
                self._greeks_scroll, text="No options with Greeks available.",
                font=_FONT_N, text_color=_T3
            ).pack(padx=8, pady=8)
            return

        cols = ["Ticker", "Type", "Strike", "Expiry", "Delta", "Gamma", "Theta/day", "Vega/1%", "IV"]
        self._render_header(self._greeks_scroll, cols)
        for og in pg.positions:
            values = [
                og.ticker, og.option_type.upper(), f"${og.strike:.0f}", str(og.expiry),
                f"{og.delta:.4f}", f"{og.gamma:.4f}",
                f"${og.theta:.2f}", f"${og.vega:.2f}", f"{og.iv:.1%}",
            ]
            self._render_data_row(self._greeks_scroll, values, [_T1] * len(values))

        ctk.CTkFrame(self._greeks_scroll, height=1, fg_color=_BG3).pack(fill="x", padx=4, pady=6)
        agg = ctk.CTkFrame(self._greeks_scroll, fg_color=_BG3, corner_radius=6)
        agg.pack(fill="x", padx=4, pady=4)
        for label, val in [
            ("Net Delta", f"{pg.net_delta:.2f}"),
            ("Total Theta", f"${pg.total_theta:.2f}/day"),
            ("Net Vega", f"${pg.net_vega:.2f}"),
            ("Net Gamma", f"{pg.net_gamma:.4f}"),
        ]:
            row = ctk.CTkFrame(agg, fg_color="transparent")
            row.pack(fill="x", padx=8, pady=2)
            ctk.CTkLabel(row, text=label, font=_FONT_B, text_color=_T2, width=120, anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=val,   font=_FONT_B, text_color=_T1, anchor="w").pack(side="left", padx=8)

    def _render_metrics(self, report: RiskReport) -> None:
        for w in self._metrics_frame.winfo_children():
            w.destroy()

        pairs = [
            ("VaR 95% (1-day, $)",          f"${report.var_95_1day:,.0f}"),
            ("Sharpe Ratio",                f"{report.sharpe_ratio:.2f}"),
            ("Sortino Ratio",               f"{report.sortino_ratio:.2f}"),
            ("Max Drawdown",                f"{report.max_drawdown:.1%}"),
            ("Beta-Wtd Delta ($, SPY-β)",   f"${report.beta_weighted_delta:,.0f}"),
        ]
        for label, val in pairs:
            row = ctk.CTkFrame(self._metrics_frame, fg_color=_BG1, corner_radius=4)
            row.pack(fill="x", padx=4, pady=2)
            ctk.CTkLabel(row, text=label, font=_FONT_N, text_color=_T2, width=180, anchor="w").pack(side="left", padx=8, pady=4)
            ctk.CTkLabel(row, text=val,   font=_FONT_B, text_color=_T1, anchor="w").pack(side="left", padx=8)
            # Selection what-if (#3): show VaR vs the full-portfolio baseline.
            if label.startswith("VaR"):
                delta = self._var_delta_view(report.var_95_1day)
                if delta is not None:
                    text, color = delta
                    ctk.CTkLabel(row, text=text, font=_FONT_B, text_color=color, anchor="w").pack(side="left")

        if report.sector_weights:
            ctk.CTkLabel(
                self._metrics_frame, text="Sector Weights", font=_FONT_H, text_color=_T1
            ).pack(anchor="w", padx=8, pady=(12, 4))
            for sector, wt in sorted(report.sector_weights.items(), key=lambda x: -x[1]):
                row = ctk.CTkFrame(self._metrics_frame, fg_color=_BG1, corner_radius=4)
                row.pack(fill="x", padx=4, pady=2)
                ctk.CTkLabel(row, text=sector, font=_FONT_N, text_color=_T2, width=180, anchor="w").pack(side="left", padx=8, pady=4)
                ctk.CTkLabel(row, text=f"{wt:.1f}%", font=_FONT_B, text_color=_T1, anchor="w").pack(side="left", padx=8)

        if report.risk_contributions:
            ctk.CTkLabel(
                self._metrics_frame, text="Contribution to Risk", font=_FONT_H, text_color=_T1
            ).pack(anchor="w", padx=8, pady=(12, 4))
            ranked = sorted(report.risk_contributions.items(), key=lambda x: -x[1])
            for i, (ticker, pct) in enumerate(ranked):
                row = ctk.CTkFrame(self._metrics_frame, fg_color=_BG1, corner_radius=4)
                row.pack(fill="x", padx=4, pady=2)
                # Top contributor highlighted red (most concentrated risk).
                val_color = _RED if i == 0 and len(ranked) > 1 else _T1
                ctk.CTkLabel(row, text=ticker, font=_FONT_N, text_color=_T2, width=180, anchor="w").pack(side="left", padx=8, pady=4)
                ctk.CTkLabel(row, text=f"{pct:.1f}%", font=_FONT_B, text_color=val_color, anchor="w").pack(side="left", padx=8)

    def _on_export_risk(self) -> None:
        """Write the current report's headline metrics to a timestamped CSV (#4).
        Exports the active (possibly filtered) selection — whatever is on screen."""
        if self._report is None:
            self._metrics_export_lbl.configure(text="Κάνε Refresh πρώτα.", text_color=_RED)
            return
        try:
            path = export_risk_report(self._report)
        except OSError as exc:
            self._metrics_export_lbl.configure(text=f"Σφάλμα: {exc}", text_color=_RED)
            return
        self._metrics_export_lbl.configure(text=f"Saved: {path.name}", text_color=_GRN)

    def _render_correlation(self, report: RiskReport) -> None:
        for w in self._corr_frame.winfo_children():
            w.destroy()

        corr = report.correlation_matrix
        if corr.empty or len(corr) < 2:
            ctk.CTkLabel(
                self._corr_frame,
                text="Need at least 2 equity positions for correlation.",
                font=_FONT_N, text_color=_T3,
            ).pack(padx=8, pady=8)
            return

        fig, ax = plt.subplots(figsize=(max(4, len(corr)), max(3, len(corr) * 0.8)))
        fig.patch.set_facecolor(_BG2)
        ax.set_facecolor(_BG2)
        im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.index)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=9, color=_T1)
        ax.set_yticklabels(corr.index, fontsize=9, color=_T1)
        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self._corr_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

    # ── Scenario / What-if Tab ──────────────────────────────────────────────────

    def _build_scenario_tab(self) -> None:
        ctrl = ctk.CTkFrame(self._tab_scenario, fg_color=_BG1, corner_radius=0)
        ctrl.pack(fill="x", padx=0, pady=(0, 4))

        # Underlying % slider + live value label
        ctk.CTkLabel(ctrl, text="Underlying:", font=_FONT_SM, text_color=_T2).pack(
            side="left", padx=(12, 4), pady=8)
        self._scn_underlying = ctk.CTkSlider(
            ctrl, from_=-20, to=20, number_of_steps=80, width=180,
            command=self._on_scenario_slider, button_color=_T1, progress_color=_T2,
        )
        self._scn_underlying.set(0)
        self._scn_underlying.pack(side="left", padx=(0, 4), pady=8)
        self._scn_underlying_lbl = ctk.CTkLabel(
            ctrl, text="0.0%", font=_FONT_B, text_color=_T1, width=48)
        self._scn_underlying_lbl.pack(side="left", padx=(0, 12), pady=8)

        self._scn_iv   = self._scenario_entry(ctrl, "IV pts:")
        self._scn_rate = self._scenario_entry(ctrl, "Rate bps:")
        self._scn_days = self._scenario_entry(ctrl, "Days fwd:")

        ctk.CTkButton(
            ctrl, text="Run", width=64, command=self._on_scenario_run,
            fg_color=_T1, hover_color=_T2, text_color="#ffffff",
            font=_FONT_B, corner_radius=5,
        ).pack(side="left", padx=(8, 12), pady=8)

        # Preset buttons
        presets = ctk.CTkFrame(self._tab_scenario, fg_color="transparent")
        presets.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(presets, text="Presets:", font=_FONT_SM, text_color=_T3).pack(
            side="left", padx=(0, 6))
        for text, kw in [
            ("−5% / +1d",      {"underlying": -5.0, "days": 1}),
            ("2008-style −20%", {"underlying": -20.0}),
            ("Vol spike +10pts", {"iv": 10.0}),
        ]:
            ctk.CTkButton(
                presets, text=text, height=22,
                fg_color=_BG3, hover_color="#cccccc", text_color=_T2,
                font=_FONT_SM, corner_radius=4,
                command=lambda k=kw: self._on_scenario_preset(**k),
            ).pack(side="left", padx=4)

        # Custom presets (#3): save the current shock inputs by name, reload later.
        saved = ctk.CTkFrame(self._tab_scenario, fg_color="transparent")
        saved.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(saved, text="Saved:", font=_FONT_SM, text_color=_T3).pack(
            side="left", padx=(0, 6))
        self._scn_preset_menu = ctk.CTkOptionMenu(
            saved, values=self._scenario_preset_names() or ["—"],
            command=self._on_load_scenario_preset,
            fg_color=_BG3, button_color=_BG3, button_hover_color="#d5d5d5",
            text_color=_T1, dropdown_fg_color=_BG1, dropdown_hover_color=_BG3,
            dropdown_text_color=_T1, font=_FONT_SM, width=150,
        )
        self._scn_preset_menu.set("—")
        self._scn_preset_menu.pack(side="left", padx=(0, 12))
        self._scn_preset_name = ctk.CTkEntry(
            saved, width=120, fg_color=_BG1, border_color=_BG3, text_color=_T1,
            font=_FONT_N, corner_radius=4, placeholder_text="όνομα preset",
        )
        self._scn_preset_name.pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            saved, text="Αποθήκευση preset", height=22,
            fg_color=_T1, hover_color=_T2, text_color="#ffffff",
            font=_FONT_SM, corner_radius=4, command=self._on_save_scenario_preset,
        ).pack(side="left", padx=4)
        self._scn_preset_msg = ctk.CTkLabel(saved, text="", font=_FONT_SM, text_color=_T3)
        self._scn_preset_msg.pack(side="left", padx=(8, 0))

        self._scenario_scroll = ctk.CTkScrollableFrame(self._tab_scenario, fg_color=_BG2)
        self._scenario_scroll.pack(fill="both", expand=True, padx=4, pady=4)
        ctk.CTkLabel(
            self._scenario_scroll,
            text="Refresh the portfolio, then set a shock and press Run.",
            font=_FONT_N, text_color=_T3,
        ).pack(padx=8, pady=8)

    def _scenario_entry(self, parent: ctk.CTkBaseClass, label: str) -> ctk.CTkEntry:
        ctk.CTkLabel(parent, text=label, font=_FONT_SM, text_color=_T2).pack(
            side="left", padx=(0, 4), pady=8)
        entry = ctk.CTkEntry(
            parent, width=56, fg_color=_BG1, border_color=_BG3, text_color=_T1,
            font=_FONT_N, corner_radius=4,
        )
        entry.insert(0, "0")
        entry.pack(side="left", padx=(0, 10), pady=8)
        return entry

    def _on_scenario_slider(self, value: float) -> None:
        self._scn_underlying_lbl.configure(text=f"{value:.1f}%")

    def _on_scenario_preset(
        self, underlying: float = 0.0, iv: float = 0.0, rate: float = 0.0, days: int = 0
    ) -> None:
        self._scn_underlying.set(underlying)
        self._on_scenario_slider(underlying)
        for entry, val in ((self._scn_iv, iv), (self._scn_rate, rate), (self._scn_days, days)):
            entry.delete(0, "end")
            entry.insert(0, str(val))
        self._on_scenario_run()

    # ── Scenario Presets (persisted) ───────────────────────────────────────────

    def _scenario_presets_path(self) -> Path:
        return Path(__file__).resolve().parents[2] / "portfolios" / "scenario_presets.json"

    def _load_scenario_presets(self) -> dict:
        """Read saved presets (name → {underlying, iv, rate, days}). Missing file
        / parse error → empty (feature simply inert)."""
        try:
            with open(self._scenario_presets_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _scenario_preset_names(self) -> list[str]:
        return sorted(self._load_scenario_presets())

    def _on_save_scenario_preset(self) -> None:
        name = self._scn_preset_name.get().strip()
        if not name:
            self._scn_preset_msg.configure(text="Δώσε όνομα.", text_color=_RED)
            return

        def _num(entry: ctk.CTkEntry) -> float:
            try:
                return float(entry.get().strip() or 0)
            except ValueError:
                return 0.0

        presets = self._load_scenario_presets()
        presets[name] = {
            "underlying": float(self._scn_underlying.get()),
            "iv": _num(self._scn_iv),
            "rate": _num(self._scn_rate),
            "days": int(_num(self._scn_days)),
        }
        path = self._scenario_presets_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(presets, fh, indent=2)
        except OSError as exc:
            self._scn_preset_msg.configure(text=f"Σφάλμα: {exc}", text_color=_RED)
            return
        self._scn_preset_menu.configure(values=self._scenario_preset_names())
        self._scn_preset_menu.set(name)
        self._scn_preset_name.delete(0, "end")
        self._scn_preset_msg.configure(text=f"Saved '{name}'.", text_color=_GRN)

    def _on_load_scenario_preset(self, name: str) -> None:
        preset = self._load_scenario_presets().get(name)
        if not preset:
            return
        # Reuses the existing preset applier (sets fields + runs the scenario).
        self._on_scenario_preset(
            underlying=float(preset.get("underlying", 0.0)),
            iv=float(preset.get("iv", 0.0)),
            rate=float(preset.get("rate", 0.0)),
            days=int(preset.get("days", 0)),
        )
        self._scn_preset_msg.configure(text=f"Loaded '{name}'.", text_color=_T3)

    def _on_scenario_run(self) -> None:
        for w in self._scenario_scroll.winfo_children():
            w.destroy()

        if self._report is None or self._last_cache is None:
            ctk.CTkLabel(
                self._scenario_scroll, text="Press Refresh first to load a portfolio.",
                font=_FONT_N, text_color=_T3,
            ).pack(padx=8, pady=8)
            return

        def _num(entry: ctk.CTkEntry) -> float:
            try:
                return float(entry.get().strip() or 0)
            except ValueError:
                return 0.0

        result = self._scenario_engine.shock(
            self._report,
            self._last_market_data,
            self._last_cache.risk_free_rate,
            underlying_pct=self._scn_underlying.get() / 100.0,
            iv_pts=_num(self._scn_iv),
            rate_bps=_num(self._scn_rate),
            days_forward=int(_num(self._scn_days)),
        )
        self._render_scenario(result)

    def _render_scenario(self, result: ScenarioResult) -> None:
        chg_color = _GRN if result.pnl_change >= 0 else _RED

        summary = ctk.CTkFrame(self._scenario_scroll, fg_color=_BG3, corner_radius=6)
        summary.pack(fill="x", padx=4, pady=(4, 8))
        rows = [
            ("Current P&L",  f"${result.current_total_pnl:+,.0f}", _T1),
            ("Shocked P&L",  f"${result.shocked_total_pnl:+,.0f}", _T1),
            ("Δ P&L",        f"${result.pnl_change:+,.0f}  ({result.shocked_pnl_pct:+.1f}% of MV)", chg_color),
            ("Shocked Net Δ", f"{result.net_delta:.2f}", _T1),
            ("Shocked Θ/day", f"${result.total_theta:,.2f}", _T1),
            ("Shocked Vega",  f"${result.net_vega:,.2f}", _T1),
            ("Shocked Gamma", f"{result.net_gamma:.4f}", _T1),
        ]
        for label, val, color in rows:
            r = ctk.CTkFrame(summary, fg_color="transparent")
            r.pack(fill="x", padx=8, pady=2)
            ctk.CTkLabel(r, text=label, font=_FONT_B, text_color=_T2, width=130, anchor="w").pack(side="left")
            ctk.CTkLabel(r, text=val, font=_FONT_B, text_color=color, anchor="w").pack(side="left", padx=8)

        self._render_header(self._scenario_scroll, ["Position", "Current P&L", "Shocked P&L", "Δ"])
        for prow in result.rows:
            ch_color = _GRN if prow.pnl_change >= 0 else _RED
            values = [
                prow.label,
                f"${prow.current_pnl:+,.0f}",
                f"${prow.shocked_pnl:+,.0f}",
                f"${prow.pnl_change:+,.0f}",
            ]
            self._render_data_row(self._scenario_scroll, values, [_T1, _T1, _T1, ch_color])

    # ── History Tab ───────────────────────────────────────────────────────────

    def _build_history_tab(self) -> None:
        # Controls bar
        ctrl = ctk.CTkFrame(self._tab_history, fg_color=_BG1, corner_radius=0)
        ctrl.pack(fill="x", padx=0, pady=(0, 4))

        ctk.CTkLabel(ctrl, text="Period:", font=_FONT_SM, text_color=_T2).pack(
            side="left", padx=(12, 4), pady=8)
        self._hist_period_btn = ctk.CTkSegmentedButton(
            ctrl,
            values=["1M", "3M", "6M", "1Y"],
            command=self._on_period_change,
            fg_color=_BG3,
            selected_color=_T1,
            selected_hover_color=_T2,
            text_color=_T1,
            font=_FONT_SM,
            width=180,
        )
        self._hist_period_btn.set("1Y")
        self._hist_period_btn.pack(side="left", padx=(0, 16), pady=8)

        ctk.CTkLabel(ctrl, text="Rolling:", font=_FONT_SM, text_color=_T2).pack(
            side="left", padx=(0, 4), pady=8)
        self._hist_window_btn = ctk.CTkSegmentedButton(
            ctrl,
            values=["20d", "30d", "60d", "90d"],
            command=self._on_window_change,
            fg_color=_BG3,
            selected_color=_T1,
            selected_hover_color=_T2,
            text_color=_T1,
            font=_FONT_SM,
            width=200,
        )
        self._hist_window_btn.set("30d")
        self._hist_window_btn.pack(side="left", pady=8)

        # Flags when History reflects the full portfolio while a position
        # selection filter is active (Greeks/Metrics follow the selection, this
        # chart does not — see #3).
        self._hist_scope_lbl = ctk.CTkLabel(
            ctrl, text="", font=_FONT_SM, text_color=_WARN
        )
        self._hist_scope_lbl.pack(side="right", padx=12, pady=8)

        # Canvas container — chart fills here
        self._history_canvas_frame = ctk.CTkFrame(
            self._tab_history, fg_color=_BG2, corner_radius=0
        )
        self._history_canvas_frame.pack(fill="both", expand=True)

        # Placeholder shown before first Refresh
        self._history_placeholder = ctk.CTkLabel(
            self._history_canvas_frame,
            text="Press Refresh to load historical analysis.",
            font=_FONT_N,
            text_color=_T3,
        )
        self._history_placeholder.pack(expand=True)

    def _on_period_change(self, value: str) -> None:
        window = int(self._hist_window_btn.get().replace("d", ""))
        self._render_history(value, window)

    def _on_window_change(self, value: str) -> None:
        period = self._hist_period_btn.get()
        window = int(value.replace("d", ""))
        self._render_history(period, window)

    def _render_history(self, period: str, window: int) -> None:
        for w in self._history_canvas_frame.winfo_children():
            w.destroy()

        if self._history_report is None:
            ctk.CTkLabel(
                self._history_canvas_frame,
                text="Press Refresh to load historical analysis.",
                font=_FONT_N, text_color=_T3,
            ).pack(expand=True)
            return

        data = self._history_report.slice_and_compute(period, window)

        if data is None:
            ctk.CTkLabel(
                self._history_canvas_frame,
                text=f"Not enough data for {period} period with {window}d window.\n"
                     "Try a longer period or shorter rolling window.",
                font=_FONT_N, text_color=_T3,
            ).pack(expand=True)
            return

        self._draw_history_figure(data, period, window)

    def _draw_history_figure(self, data: dict, period: str, window: int) -> None:
        fig, axes = plt.subplots(
            5, 1,
            sharex=True,
            figsize=(12, 11),
            gridspec_kw={"height_ratios": [2.5, 1.5, 1.5, 1.5, 1.5], "hspace": 0.06},
        )
        fig.patch.set_facecolor(_BG2)

        # ── 1. Equity Curve ────────────────────────────────────────────────────
        ax = axes[0]
        eq  = data["equity"]  * 100
        bch = data["benchmark"] * 100
        ax.plot(eq.index,  eq,  color="#1565c0", linewidth=1.6, label="Portfolio", zorder=3)
        ax.plot(bch.index, bch, color="#888888", linewidth=1.2, linestyle="--",
                label="SPY", alpha=0.85, zorder=2)
        ax.axhline(0, color=_BG3, linewidth=0.8)
        ax.fill_between(eq.index, eq, 0,
                        where=(eq >= 0), color="#1565c0", alpha=0.08, zorder=1)
        ax.fill_between(eq.index, eq, 0,
                        where=(eq < 0),  color=_RED,     alpha=0.10, zorder=1)
        ax.set_ylabel("Return (%)", fontsize=9, color=_T2)
        ax.set_title("Equity Curve vs SPY", fontsize=10, loc="left", color=_T1, pad=4)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.6)

        # ── 2. Drawdown ────────────────────────────────────────────────────────
        ax = axes[1]
        dd = data["drawdown"] * 100
        ax.fill_between(dd.index, dd, 0, color=_RED, alpha=0.35, zorder=1)
        ax.plot(dd.index, dd, color=_RED, linewidth=1.0, zorder=2)
        ax.set_ylabel("Drawdown (%)", fontsize=9, color=_T2)
        ax.set_title("Drawdown", fontsize=10, loc="left", color=_T1, pad=4)

        # ── 3. Rolling Sharpe + Sortino ────────────────────────────────────────
        ax = axes[2]
        sh = data["sharpe"]
        so = data["sortino"]
        ax.plot(sh.index, sh, color=_GRN,     linewidth=1.4, label=f"Sharpe ({window}d)", zorder=3)
        ax.plot(so.index, so, color="#1565c0", linewidth=1.1, linestyle="--",
                label=f"Sortino ({window}d)", alpha=0.85, zorder=2)
        ax.axhline(0, color=_BG3, linewidth=0.8)
        ax.axhline(1, color=_GRN, linewidth=0.6, linestyle=":", alpha=0.6)
        ax.set_ylabel("Ratio", fontsize=9, color=_T2)
        ax.set_title("Rolling Sharpe / Sortino", fontsize=10, loc="left", color=_T1, pad=4)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.6)

        # ── 4. Rolling VaR 95% ────────────────────────────────────────────────
        ax = axes[3]
        var = data["var_pct"]
        ax.fill_between(var.index, var, 0, color="#e67e22", alpha=0.30, zorder=1)
        ax.plot(var.index, var, color="#e67e22", linewidth=1.4,
                label=f"VaR 95% ({window}d)", zorder=2)
        ax.set_ylabel("VaR (%/day)", fontsize=9, color=_T2)
        ax.set_title("Rolling VaR 95% (1-day, %)", fontsize=10, loc="left", color=_T1, pad=4)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.6)

        # ── 5. Rolling Beta ────────────────────────────────────────────────────
        ax = axes[4]
        beta = data["beta"]
        ax.plot(beta.index, beta, color="#7b1fa2", linewidth=1.4,
                label=f"Beta ({window}d)", zorder=3)
        ax.axhline(1, color=_BG3,     linewidth=0.8, linestyle="--")
        ax.axhline(0, color=_BG3,     linewidth=0.8)
        ax.fill_between(beta.index, beta, 1,
                        where=(beta > 1),  color="#7b1fa2", alpha=0.08)
        ax.fill_between(beta.index, beta, 1,
                        where=(beta <= 1), color="#888888", alpha=0.06)
        ax.set_ylabel("Beta vs SPY", fontsize=9, color=_T2)
        ax.set_title("Rolling Beta", fontsize=10, loc="left", color=_T1, pad=4)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.6)

        # ── Common axis styling ────────────────────────────────────────────────
        for ax in axes:
            ax.set_facecolor(_BG1)
            ax.tick_params(labelsize=8, colors=_T2, length=3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(_BG3)
            ax.spines["bottom"].set_color(_BG3)
            ax.grid(True, color=_BG3, linewidth=0.5, alpha=0.8)
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("left")

        # X-axis date formatting on bottom panel only
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
        fig.autofmt_xdate(rotation=25, ha="right")

        fig.tight_layout(pad=1.2)

        canvas = FigureCanvasTkAgg(fig, master=self._history_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

    # ── Top Bar Summary ───────────────────────────────────────────────────────

    def _update_summary(self, report: RiskReport) -> None:
        mv = report.total_market_value
        pnl = report.total_unrealized_pnl
        pnl_color = _GRN if pnl >= 0 else _RED
        nd = report.portfolio_greeks.net_delta if report.portfolio_greeks else 0.0
        th = report.portfolio_greeks.total_theta if report.portfolio_greeks else 0.0

        # Greek limit breaches (§2.6): only Δ and Θ have top-bar labels to flag.
        nd_breach, th_breach = _greek_limit_breaches(self._risk_limits, nd, th)

        self._lbl_total_val.configure(text=f"Total: ${mv:,.0f}")
        self._lbl_pnl.configure(text=f"P&L: ${pnl:+,.0f}", text_color=pnl_color)
        self._lbl_delta.configure(
            text=f"ΔNet: {nd:.2f}" + (" ⚠ limit" if nd_breach else ""),
            text_color=_RED if nd_breach else _T1,
        )
        self._lbl_theta.configure(
            text=f"Θ/day: ${th:.2f}" + (" ⚠ limit" if th_breach else ""),
            text_color=_RED if th_breach else _T1,
        )
        self._lbl_updated.configure(
            text=f"Last updated: {datetime.now().strftime('%H:%M:%S')}",
            text_color=_T3,   # reset any prior stale/error highlight
        )

    # ── Source Selector ───────────────────────────────────────────────────────

    def _on_source_change(self, value: str) -> None:
        if value == "Live (IBKR)":
            self._connector = IBKRConnector()
            self._add_btn.configure(state="disabled", fg_color=_BG3, text_color=_T3)
        else:
            self._connector = YFinanceConnector()
            self._add_btn.configure(state="normal", fg_color=_GRN, text_color="#ffffff")

    # ── Refresh ───────────────────────────────────────────────────────────────

    def _on_refresh(self) -> None:
        if self._loading:
            return
        self._loading = True
        threading.Thread(target=self._fetch_and_render, daemon=True).start()

    def _fetch_and_render(self) -> None:
        try:
            portfolio, market_data = self._connector.get_portfolio()
            # Single network step: one shared download for both engines (§1.3).
            cache          = self._risk_engine.fetch(portfolio)
            report         = self._risk_engine.compute(portfolio, market_data, cache)
            history_report = self._history_engine.compute(
                portfolio, report.total_market_value, market_data, history=cache
            )
            # All equity tickers get an HV cone — option underlyings first (they
            # also carry an IV line), then plain stocks/ETFs (HV cone only).
            underlyings = list(dict.fromkeys(
                [o.ticker for o in report.option_rows]
                + [s.ticker for s in report.stock_rows]
            ))
            iv_report = self._vol_engine.compute(underlyings, market_data, cache)
            self.after(
                0, self._apply_report,
                report, history_report, portfolio, market_data, cache, iv_report,
            )
        except (ConnectionError, PermissionError) as exc:
            self.after(0, self._show_error, str(exc))
        except Exception as exc:
            logger.exception("Unexpected error in portfolio refresh")
            self.after(0, self._show_error, f"Unexpected error: {exc}")
        finally:
            self._loading = False

    def _apply_report(
        self,
        report: RiskReport,
        history_report: Optional[RiskHistoryReport] = None,
        portfolio: Optional[Portfolio] = None,
        market_data: Optional[dict] = None,
        cache: Optional[MarketHistoryCache] = None,
        iv_report: Optional[IVReport] = None,
    ) -> None:
        self._report         = report
        self._full_report    = report
        self._history_report = history_report
        self._iv_report      = iv_report
        if portfolio is not None:
            self._last_portfolio   = portfolio
            self._last_market_data = market_data or {}
            self._last_cache       = cache
            # Reset selection — all positions selected on fresh Refresh
            self._pos_vars.clear()
        self._update_summary(report)
        self._render_positions(report)
        # Fresh refresh re-selects everything, so the scope notice clears here.
        self._update_scope_notices()
        # The heavy panels are only drawn while the section is expanded;
        # otherwise defer until the user opens it (render-on-demand).
        if self._risk_expanded:
            self._sync_risk_section()
        else:
            self._risk_dirty = True
        # If this refresh followed an Add Position, show the before/after panel (#2).
        if self._pending_add is not None:
            self._show_add_comparison(report)

    def _show_error(self, msg: str) -> None:
        # A failed refresh has no "after" numbers — drop any pending comparison.
        self._pending_add = None
        for w in self._positions_scroll.winfo_children():
            w.destroy()
        ctk.CTkLabel(
            self._positions_scroll, text=f"Error: {msg}",
            font=_FONT_N, text_color=_RED,
        ).pack(padx=8, pady=8)
        # The risk panels still hold the last good data; flag it as stale so those
        # numbers aren't mistaken for fresh ones (non-destructive — charts kept).
        self._lbl_updated.configure(
            text=f"⚠ Refresh failed — last good data {datetime.now():%H:%M:%S}",
            text_color=_RED,
        )

    # ── Position Selection ────────────────────────────────────────────────────

    def _on_position_toggle(self) -> None:
        if self._last_portfolio is None or self._last_cache is None:
            return
        self._update_scope_notices()
        selected_keys = {k for k, var in self._pos_vars.items() if var.get()}
        filtered_positions = [
            p for p in self._last_portfolio.positions
            if f"{p.ticker}::{p.position_type}" in selected_keys
        ]
        if not filtered_positions:
            # Nothing selected → don't leave the previous (full-portfolio) numbers
            # on screen. Show an explicit empty state instead.
            self._report = None
            self._render_empty_selection()
            if not self._risk_expanded:
                self._risk_dirty = True
            return
        filtered_portfolio = self._last_portfolio.model_copy(
            update={"positions": filtered_positions}
        )
        # Pure recompute against the cached returns/sectors — no network I/O,
        # so this is safe inline on the UI thread (§1.3 / §6.2).
        report = self._risk_engine.compute(
            filtered_portfolio, self._last_market_data, self._last_cache
        )
        self._report = report
        self._update_summary(report)
        # Defer the panel redraw (incl. the Correlation heatmap) if the section
        # is collapsed; it'll be drawn on next expand.
        if self._risk_expanded:
            self._render_risk_panels(report)
        else:
            self._risk_dirty = True

    def _on_select_all(self) -> None:
        for var in self._pos_vars.values():
            var.set(True)
        self._on_position_toggle()

    def _on_deselect_all(self) -> None:
        for var in self._pos_vars.values():
            var.set(False)
        self._on_position_toggle()

    def _render_empty_selection(self) -> None:
        """No positions selected — zero the top-bar summary and clear the risk
        panels so stale (full-portfolio) numbers aren't left on screen."""
        self._lbl_total_val.configure(text="Total: $0")
        self._lbl_pnl.configure(text="P&L: $0", text_color=_T1)
        self._lbl_delta.configure(text="ΔNet: 0.00", text_color=_T1)
        self._lbl_theta.configure(text="Θ/day: $0.00", text_color=_T1)
        for frame in (self._greeks_scroll, self._metrics_frame, self._corr_frame):
            for w in frame.winfo_children():
                w.destroy()
            ctk.CTkLabel(
                frame, text="No positions selected.",
                font=_FONT_N, text_color=_T3,
            ).pack(padx=8, pady=8)

    def _selection_is_partial(self) -> bool:
        """True when at least one position is deselected — the risk panels then
        reflect a subset while History/Volatility still show the full portfolio."""
        return bool(self._pos_vars) and any(not v.get() for v in self._pos_vars.values())

    def _update_scope_notices(self) -> None:
        """Flag on History/Volatility that they ignore the position selection."""
        text = "⚠ Full portfolio — ignores selection" if self._selection_is_partial() else ""
        self._hist_scope_lbl.configure(text=text)
        self._vol_scope_lbl.configure(text=text)

    # ── Trade Entry Form ──────────────────────────────────────────────────────


    # ── Volatility Tab ────────────────────────────────────────────────────────

    def _build_volatility_tab(self) -> None:
        # Controls bar
        ctrl = ctk.CTkFrame(self._tab_vol, fg_color=_BG1, corner_radius=0)
        ctrl.pack(fill="x", padx=0, pady=(0, 4))

        ctk.CTkLabel(ctrl, text="Ticker:", font=_FONT_SM, text_color=_T2).pack(
            side="left", padx=(12, 4), pady=8)
        self._vol_ticker_menu = ctk.CTkOptionMenu(
            ctrl,
            values=["—"],
            command=self._on_vol_ticker_change,
            fg_color=_BG3, button_color=_BG3, button_hover_color="#d5d5d5",
            text_color=_T1, dropdown_fg_color=_BG1,
            dropdown_hover_color=_BG3, dropdown_text_color=_T1,
            font=_FONT_SM, width=100,
        )
        self._vol_ticker_menu.pack(side="left", padx=(0, 16), pady=8)

        ctk.CTkLabel(ctrl, text="Period:", font=_FONT_SM, text_color=_T2).pack(
            side="left", padx=(0, 4), pady=8)
        self._vol_period_btn = ctk.CTkSegmentedButton(
            ctrl,
            values=["1M", "3M", "6M", "1Y"],
            command=self._on_vol_period_change,
            fg_color=_BG3, selected_color=_T1, selected_hover_color=_T2,
            text_color=_T1, font=_FONT_SM, width=180,
        )
        self._vol_period_btn.set("1Y")
        self._vol_period_btn.pack(side="left", pady=8)

        # Same full-portfolio notice as History (see #3).
        self._vol_scope_lbl = ctk.CTkLabel(
            ctrl, text="", font=_FONT_SM, text_color=_WARN
        )
        self._vol_scope_lbl.pack(side="right", padx=12, pady=8)

        self._vol_canvas_frame = ctk.CTkFrame(self._tab_vol, fg_color=_BG2, corner_radius=0)
        self._vol_canvas_frame.pack(fill="both", expand=True)
        ctk.CTkLabel(
            self._vol_canvas_frame,
            text="Press Refresh to load volatility analysis.",
            font=_FONT_N, text_color=_T3,
        ).pack(expand=True)

    def _on_vol_ticker_change(self, value: str) -> None:
        self._render_volatility()

    def _on_vol_period_change(self, value: str) -> None:
        self._render_volatility()

    def _render_volatility(self) -> None:
        for w in self._vol_canvas_frame.winfo_children():
            w.destroy()

        if self._iv_report is None or not self._iv_report.metrics:
            ctk.CTkLabel(
                self._vol_canvas_frame,
                text="Press Refresh to load volatility analysis.",
                font=_FONT_N, text_color=_T3,
            ).pack(expand=True)
            return

        # Update ticker menu
        tickers = self._iv_report.tickers
        self._vol_ticker_menu.configure(values=tickers)
        current = self._vol_ticker_menu.get()
        if current not in tickers:
            self._vol_ticker_menu.set(tickers[0])
            current = tickers[0]

        metrics = next((m for m in self._iv_report.metrics if m.ticker == current), None)
        if metrics is None:
            return

        self._draw_vol_figure(metrics, self._vol_period_btn.get())

    def _slice_period(self, series: pd.Series, period: str) -> pd.Series:
        days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}.get(period, 365)
        # Match the cutoff's tz-awareness to the index so the comparison can't
        # raise on tz-aware series (naive index → naive now).
        tz = getattr(series.index, "tz", None)
        cutoff = pd.Timestamp.now(tz=tz) - pd.Timedelta(days=days)
        return series[series.index >= cutoff]

    def _draw_vol_figure(self, m, period: str = "1Y") -> None:
        has_snapshots = not m.snapshots.empty and "current_iv" in m.snapshots.columns

        # Panel 3 always present: real snapshot history when available, else a
        # placeholder so the slot reads as "coming soon" rather than blank.
        fig, axes = plt.subplots(
            3, 1, sharex=False,
            figsize=(12, 9),
            gridspec_kw={"height_ratios": [2.5, 1.2, 1.5], "hspace": 0.35},
        )
        fig.patch.set_facecolor(_BG2)

        # ── Panel 1: Price + HV Cone ───────────────────────────────────────────
        ax1 = axes[0]
        ax1_r = ax1.twinx()   # right axis for HV %

        price = self._slice_period(m.price, period)
        if not price.empty:
            ax1.plot(price.index, price.values, color=_T1, linewidth=1.4,
                     label=m.ticker, zorder=4)
            ax1.set_ylabel("Price ($)", fontsize=9, color=_T1)
            ax1.tick_params(axis="y", labelsize=8, colors=_T1)

        for w in HV_WINDOWS:
            series = m.hv_series.get(w)
            if series is not None and not series.empty:
                series = self._slice_period(series, period)
                ax1_r.plot(series.index, series.values,
                           color=HV_COLORS[w], linewidth=1.1,
                           linestyle="--", alpha=0.85, label=f"HV{w}", zorder=3)

        if m.current_iv is not None:
            ax1_r.axhline(m.current_iv, color="#e67e22", linewidth=1.4,
                          linestyle=":", label=f"IV {m.current_iv:.1f}%", zorder=5)

        ax1_r.set_ylabel("Volatility (%)", fontsize=9, color=_T2)
        ax1_r.tick_params(axis="y", labelsize=8, colors=_T2)

        # Combined legend
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", framealpha=0.6)
        ax1.set_title(f"{m.ticker} — Price & HV Cone (9 / 21 / 42 / 55 / 89 / 200)",
                      fontsize=10, loc="left", color=_T1, pad=4)

        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        fig.autofmt_xdate(rotation=20, ha="right")

        # ── Panel 2: HV Rank / Percentile gauge ───────────────────────────────
        ax2 = axes[1]
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        ax2.set_xlabel("HV Rank / Percentile (based on HV21, last 1Y)", fontsize=9, color=_T2)

        # Background zones
        ax2.axvspan(0,              IV_RANK_LOW,  facecolor=_GRN,      alpha=0.12)
        ax2.axvspan(IV_RANK_LOW,    IV_RANK_HIGH, facecolor="#e67e22",  alpha=0.10)
        ax2.axvspan(IV_RANK_HIGH,   100,           facecolor=_RED,      alpha=0.12)

        # Zone labels
        ax2.text(IV_RANK_LOW / 2,       0.5, f"Low Vol\n0–{IV_RANK_LOW}%",
                 ha="center", va="center", fontsize=8, color=_GRN, fontweight="bold")
        ax2.text((IV_RANK_LOW + IV_RANK_HIGH) / 2, 0.5, f"Neutral\n{IV_RANK_LOW}–{IV_RANK_HIGH}%",
                 ha="center", va="center", fontsize=8, color="#e67e22", fontweight="bold")
        ax2.text((IV_RANK_HIGH + 100) / 2,  0.5, f"High Vol\n{IV_RANK_HIGH}–100%",
                 ha="center", va="center", fontsize=8, color=_RED, fontweight="bold")

        # HV Rank marker
        if m.hv_rank is not None:
            rank = min(max(m.hv_rank, 0), 100)
            ax2.axvline(rank, color="#1565c0", linewidth=2.5, zorder=5)
            ax2.text(rank, 0.88, f"HV Rank\n{rank:.0f}%",
                     ha="center", va="top", fontsize=8, color="#1565c0", fontweight="bold")

        # HV Percentile marker
        if m.hv_percentile is not None:
            pct = min(max(m.hv_percentile, 0), 100)
            ax2.axvline(pct, color="#7b1fa2", linewidth=2.0, linestyle="--", zorder=4)
            ax2.text(pct, 0.12, f"HV %ile\n{pct:.0f}%",
                     ha="center", va="bottom", fontsize=8, color="#7b1fa2")

        # Current HV values table below gauge
        hv_text = "  ".join(
            f"HV{w}: {m.current_hv.get(w):.1f}%" if m.current_hv.get(w) is not None else f"HV{w}: —"
            for w in HV_WINDOWS
        )
        if m.current_iv is not None:
            hv_text += f"     IV (current): {m.current_iv:.1f}%"
        ax2.set_title(hv_text, fontsize=8, loc="left", color=_T2, pad=6)
        ax2.tick_params(axis="x", labelsize=8, colors=_T2)

        # ── Panel 3: IV Snapshots ──────────────────────────────────────────────
        ax3 = axes[2]
        if has_snapshots:
            snap = m.snapshots
            iv_col = snap["current_iv"].dropna()
            if not iv_col.empty:
                ax3.plot(iv_col.index, iv_col.values, color="#e67e22",
                         linewidth=1.4, marker="o", markersize=3, label="IV (snapshots)")
            for w, col_name in [(21, "hv21"), (42, "hv42")]:
                if col_name in snap.columns:
                    s = snap[col_name].dropna()
                    if not s.empty:
                        ax3.plot(s.index, s.values, color=HV_COLORS[w],
                                 linewidth=1.0, linestyle="--", label=f"HV{w}", alpha=0.8)
            ax3.set_ylabel("Vol (%)", fontsize=9, color=_T2)
            ax3.set_title("IV & HV History (from daily snapshots)", fontsize=10,
                          loc="left", color=_T1, pad=4)
            ax3.legend(fontsize=8, loc="upper left", framealpha=0.6)
            ax3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax3.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=8))
            fig.autofmt_xdate(rotation=20, ha="right")
        else:
            # No snapshot history yet — show a placeholder instead of an empty panel.
            ax3.set_xticks([])
            ax3.set_yticks([])
            ax3.text(0.5, 0.5,
                     "IV History — χωρίς αποθηκευμένα snapshots ακόμη\n"
                     "(συσσωρεύεται με κάθε Refresh)",
                     ha="center", va="center", fontsize=11, color=_T3,
                     transform=ax3.transAxes)
            ax3.set_title("IV & HV History", fontsize=10, loc="left", color=_T1, pad=4)

        # Common axis styling
        for ax in axes:
            ax.set_facecolor(_BG1)
            ax.tick_params(labelsize=8, colors=_T2, length=3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_color(_BG3)
            ax.spines["left"].set_color(_BG3)
            ax.spines["bottom"].set_color(_BG3)
            ax.grid(True, axis="y", color=_BG3, linewidth=0.5, alpha=0.8)

        fig.tight_layout(pad=1.5)
        canvas = FigureCanvasTkAgg(fig, master=self._vol_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)
    # ── Add-Position Workflows ─────────────────────────────────────────────────

    def _var_delta_view(self, current_var: float) -> Optional[tuple[str, str]]:
        """VaR-vs-baseline annotation for the Risk Metrics tab (#3). Returns
        (text, color) when a partial selection is active, else None. Green when
        the selection lowers VaR, red when it raises it. No recompute — reads the
        already-computed full-portfolio report as the baseline."""
        if not self._selection_is_partial() or self._full_report is None:
            return None
        base = self._full_report.var_95_1day
        if base == current_var:
            return None
        pct = (current_var - base) / base * 100 if base else 0.0
        lower = current_var < base
        sign = "−" if lower else "+"
        text = f"  (${base:,.0f} → ${current_var:,.0f}, Δ {sign}{abs(pct):.0f}%)"
        return text, (_GRN if lower else _RED)

    def _on_add_position_clicked(self) -> None:
        """Pre-trade risk snapshot (#1): show current VaR / top contributor /
        top-3 sectors, then let the user continue to the entry form or cancel."""
        snap = ctk.CTkToplevel(self)
        snap.title("Πριν προσθέσεις θέση")
        snap.geometry("380x270")
        snap.resizable(False, False)
        snap.transient(self.winfo_toplevel())

        body = ctk.CTkFrame(snap, fg_color=_BG1)
        body.pack(fill="both", expand=True, padx=12, pady=12)
        ctk.CTkLabel(
            body, text="Τρέχον ρίσκο χαρτοφυλακίου", font=_FONT_H, text_color=_T1
        ).pack(anchor="w", pady=(0, 8))

        report = self._full_report
        if report is None:
            ctk.CTkLabel(
                body, text="Δεν υπάρχουν δεδομένα — κάνε Refresh για snapshot.",
                font=_FONT_N, text_color=_T3, wraplength=340, justify="left",
            ).pack(anchor="w", pady=4)
        else:
            ctk.CTkLabel(
                body, text=f"VaR 95% (1d):  ${report.var_95_1day:,.0f}",
                font=_FONT_B, text_color=_T1,
            ).pack(anchor="w", pady=2)
            if report.risk_contributions:
                tkr, pct = max(report.risk_contributions.items(), key=lambda x: x[1])
                ctk.CTkLabel(
                    body, text=f"Top risk contributor:  {tkr}  ({pct:.1f}%)",
                    font=_FONT_N, text_color=_T2,
                ).pack(anchor="w", pady=2)
            if report.sector_weights:
                top3 = sorted(report.sector_weights.items(), key=lambda x: -x[1])[:3]
                txt = "   ·   ".join(f"{s} {w:.0f}%" for s, w in top3)
                ctk.CTkLabel(
                    body, text=f"Top sectors:  {txt}", font=_FONT_SM, text_color=_T2,
                    wraplength=340, justify="left",
                ).pack(anchor="w", pady=2)

        btns = ctk.CTkFrame(body, fg_color="transparent")
        btns.pack(side="bottom", fill="x", pady=(12, 0))
        ctk.CTkButton(
            btns, text="Ακύρωση", command=snap.destroy,
            fg_color=_BG3, hover_color="#cccccc", text_color=_T2,
            font=_FONT_B, corner_radius=5,
        ).pack(side="right", padx=(6, 0))
        ctk.CTkButton(
            btns, text="Συνέχεια",
            command=lambda: (snap.destroy(), self._open_trade_form()),
            fg_color=_GRN, hover_color="#2e7d32", text_color="#ffffff",
            font=_FONT_B, corner_radius=5,
        ).pack(side="right")
        snap.focus()

    def _note_pending_add(self, ticker: str) -> None:
        """Snapshot pre-add portfolio risk so the post-add refresh can render a
        before/after panel (#2). Baseline is the full-portfolio report."""
        base = self._full_report
        self._pending_add = {
            "ticker": ticker,
            "before_var": base.var_95_1day if base else None,
            "before_sectors": set(base.sector_weights) if base else set(),
        }

    def _show_add_comparison(self, report: RiskReport) -> None:
        """Render the inline before/after panel after a position was added (#2).
        Auto-dismisses after 10s or on ✕. `report` is the fresh full report."""
        ctx, self._pending_add = self._pending_add, None
        if ctx is None:
            return
        self._close_add_comparison()

        before = ctx["before_var"]
        parts = [f"Νέα θέση: {ctx['ticker']}"]
        if before is not None:
            parts.append(f"VaR: ${before:,.0f} → ${report.var_95_1day:,.0f}")
        else:
            parts.append(f"VaR: ${report.var_95_1day:,.0f}")
        new_sectors = set(report.sector_weights) - ctx["before_sectors"]
        if new_sectors:
            parts.append("Sector: +" + ", ".join(sorted(new_sectors)))

        panel = ctk.CTkFrame(self._cmp_host, fg_color=_AMBER_BG, corner_radius=6)
        panel.pack(fill="x", padx=8, pady=(0, 4))
        ctk.CTkLabel(
            panel, text="   |   ".join(parts), font=_FONT_B, text_color=_T1, anchor="w"
        ).pack(side="left", padx=12, pady=6)
        ctk.CTkButton(
            panel, text="✕", width=24, height=24,
            fg_color="transparent", hover_color="#e6d49a", text_color=_T2,
            font=_FONT_B, command=self._close_add_comparison,
        ).pack(side="right", padx=(0, 8), pady=4)
        self._cmp_panel = panel
        self._cmp_after_id = self.after(10_000, self._close_add_comparison)

    def _close_add_comparison(self) -> None:
        """Tear down the before/after panel and cancel its auto-dismiss timer."""
        if self._cmp_after_id is not None:
            self.after_cancel(self._cmp_after_id)
            self._cmp_after_id = None
        if self._cmp_panel is not None:
            self._cmp_panel.destroy()
            self._cmp_panel = None

    def _open_trade_form(self) -> None:
        form = _TradeEntryToplevel(self)
        form.focus()


class _TradeEntryToplevel(ctk.CTkToplevel):

    def __init__(self, parent: PortfolioRiskTab) -> None:
        super().__init__(parent)
        self._parent = parent
        self.title("Add Position")
        self.geometry("400x480")
        self.resizable(False, False)

        self._type_var = ctk.StringVar(value="Stock")
        ctk.CTkSegmentedButton(
            self,
            values=["Stock", "ETF", "Option"],
            variable=self._type_var,
            command=self._on_type_change,
            fg_color=_BG3,
            selected_color=_T1,
            selected_hover_color=_T2,
            text_color=_T1,
        ).pack(fill="x", padx=16, pady=12)

        self._fields_frame = ctk.CTkFrame(self, fg_color="transparent")
        self._fields_frame.pack(fill="both", expand=True, padx=16)

        self._build_stock_fields()

        self._lbl_error = ctk.CTkLabel(
            self, text="", font=_FONT_SM, text_color=_RED, wraplength=360, anchor="w"
        )
        self._lbl_error.pack(fill="x", padx=16, pady=(0, 4))

        ctk.CTkButton(
            self,
            text="Add",
            command=self._on_submit,
            fg_color=_GRN,
            hover_color="#2e7d32",
            text_color="#ffffff",
            font=_FONT_B,
            corner_radius=5,
        ).pack(fill="x", padx=16, pady=(0, 12))

    def _field(self, label: str, default: str = "") -> ctk.CTkEntry:
        ctk.CTkLabel(
            self._fields_frame, text=label, font=_FONT_SM, text_color=_T2, anchor="w"
        ).pack(fill="x", pady=(6, 0))
        entry = ctk.CTkEntry(
            self._fields_frame,
            fg_color=_BG1, border_color=_BG3, text_color=_T1,
            font=_FONT_N, corner_radius=4,
        )
        entry.pack(fill="x", pady=(0, 2))
        if default:
            entry.insert(0, default)
        return entry

    def _clear_fields(self) -> None:
        for w in self._fields_frame.winfo_children():
            w.destroy()

    def _build_stock_fields(self) -> None:
        self._e_ticker = self._field("Ticker")
        self._e_shares = self._field("Shares")
        self._e_price  = self._field("Avg Cost (price per share)")
        self._e_date   = self._field("Entry Date (YYYY-MM-DD)", default=date.today().isoformat())
        self._e_otype  = None

    def _build_option_fields(self) -> None:
        self._e_ticker    = self._field("Ticker (underlying)")
        self._e_otype_seg = ctk.CTkSegmentedButton(
            self._fields_frame,
            values=["call", "put"],
            fg_color=_BG3, selected_color=_T1, text_color=_T1,
        )
        self._e_otype_seg.set("call")
        self._e_otype_seg.pack(fill="x", pady=(4, 2))
        self._e_strike    = self._field("Strike Price")
        self._e_expiry    = self._field("Expiry (YYYY-MM-DD)")
        self._e_contracts = self._field("Contracts")
        self._e_premium   = self._field("Avg Premium (per share)")
        self._e_date      = self._field("Entry Date (YYYY-MM-DD)", default=date.today().isoformat())

    def _on_type_change(self, value: str) -> None:
        self._clear_fields()
        if value == "Option":
            self._build_option_fields()
        else:
            self._build_stock_fields()

    def _show_form_error(self, msg: str) -> None:
        self._lbl_error.configure(text=msg)

    def _on_submit(self) -> None:
        self._lbl_error.configure(text="")

        pos_type = self._type_var.get().lower()
        actual_type = "option" if pos_type == "option" else pos_type  # stock / etf / option

        ticker = self._e_ticker.get().strip().upper()
        if not ticker:
            self._show_form_error("Ticker is required.")
            return

        # Parse and validate numeric fields
        try:
            if actual_type in ("stock", "etf"):
                shares = float(self._e_shares.get())
                avg_cost = float(self._e_price.get())
                if shares <= 0:
                    self._show_form_error("Shares must be greater than 0.")
                    return
                if avg_cost <= 0:
                    self._show_form_error("Avg Cost must be greater than 0.")
                    return
            else:
                strike = float(self._e_strike.get())
                contracts = int(self._e_contracts.get())
                premium = float(self._e_premium.get())
                if strike <= 0:
                    self._show_form_error("Strike must be greater than 0.")
                    return
                if contracts <= 0:
                    self._show_form_error("Contracts must be at least 1.")
                    return
        except ValueError:
            self._show_form_error("Invalid number in shares / price / strike / contracts.")
            return

        # Parse and validate dates — always store as ISO YYYY-MM-DD
        try:
            entry_date_iso = _parse_date(self._e_date.get().strip()).isoformat()
        except ValueError:
            self._show_form_error(
                "Invalid Entry Date. Use YYYY-MM-DD (e.g. 2026-06-19)."
            )
            return

        if actual_type == "option":
            try:
                expiry_iso = _parse_date(self._e_expiry.get().strip()).isoformat()
            except ValueError:
                self._show_form_error(
                    "Invalid Expiry date. Use YYYY-MM-DD (e.g. 2026-12-19)."
                )
                return

        # Build payload with clean ISO dates
        if actual_type in ("stock", "etf"):
            data = {
                "ticker": ticker,
                "position_type": actual_type,
                "shares": shares,
                "avg_cost": avg_cost,
                "entry_date": entry_date_iso,
                "currency": "USD",
            }
        else:
            data = {
                "ticker": ticker,
                "position_type": "option",
                "option_type": self._e_otype_seg.get(),
                "strike": strike,
                "expiry": expiry_iso,
                "contracts": contracts,
                "avg_cost": premium,
                "entry_date": entry_date_iso,
                "currency": "USD",
            }

        if isinstance(self._parent._connector, YFinanceConnector):
            self._parent._connector.save_position(data)
            self.destroy()
            # Snapshot pre-add risk, then pull a fresh portfolio. The post-refresh
            # before/after panel (#2) fires from _apply_report.
            self._parent._note_pending_add(ticker)
            self._parent._on_refresh()
        else:
            self.destroy()
