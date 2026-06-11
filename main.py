import sys
import gc
import logging
from datetime import datetime
from pathlib import Path

# ── Structured logging (file + console, UTF-8) ───────────────────────────────
_log_path = Path(__file__).parent / "trading_bot.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
    handlers=[
        logging.FileHandler(str(_log_path), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("QuantBot")

import app_paths  # noqa: F401  — installs source-package paths before first-party imports

import customtkinter as ctk
import r_analytics_bridge
from data_bridge import BybitBridge
from Telegram_notifier import TelegramNotifier
from signal_logger import SignalLogger
from ui_builder import UIBuilderMixin
from engine import BotEngineMixin
from charts import ChartingMixin
from event_bus import EventBus
from engine_events import (
    EngineState,
    WaterfallProgressEvent,
    WaterfallErrorEvent,
    WaterfallResultEvent,
)
from engine import _disp_color, _disp_bg


class QuantBotApp(ctk.CTk, UIBuilderMixin, BotEngineMixin, ChartingMixin):

    def __init__(self):
        super().__init__()

        self.title("No-Code Quant Bot v3.6 - Dual MTF Engine")
        self.geometry("1500x950")
        ctk.set_appearance_mode("light")

        # Tkinter + worker threads: CTk widgets/Variables/Images form reference
        # cycles, so they are reclaimed by the *cyclic* garbage collector — which
        # can run on ANY thread (e.g. a backtest / batch-fetch worker). When a
        # Variable/Image finalizer runs off the main thread it calls Tcl from the
        # wrong thread → "main thread is not in main loop" and the fatal
        # "Tcl_AsyncDelete: async handler deleted by the wrong thread" crash.
        # Fix: disable automatic GC and collect periodically on the main thread,
        # so every CTk finalizer fires on the Tk thread.
        gc.disable()
        self._gc_after_id = self.after(2000, self._collect_garbage)

        self.bridge        = BybitBridge()
        self.notifier      = TelegramNotifier()
        self.signal_logger = SignalLogger()
        self.rules_list              = []
        self.gate_rules_list         = []
        self.mtf_behavior_rules_list = []
        self.is_live         = False

        # Immutable engine state (replaces four mutable dicts)
        self._engine_state: EngineState = EngineState.empty()

        # Event bus — bridges worker threads to the Tkinter main thread
        self.bus = EventBus(poll_interval_ms=50)

        # Scanner state
        self._scanner_states        = {}
        self._scanner_bull_can_fire = {}
        self._scanner_bear_can_fire = {}
        self._scanner_running       = False

        self._loop_after_id = None
        self._exec_engine   = None   # set by LiveTradingApp when trading is enabled

        self._r_analytics = r_analytics_bridge.load_r_analytics()

        self.protocol("WM_DELETE_WINDOW", self._on_closing)
        self.build_ui()
        self.refresh_strategy_list()
        self._subscribe_bus_handlers()
        self.bus.start(self)
        logger.info("QuantBotApp started.")

    # ── Event bus wiring ──────────────────────────────────────────────────────

    def _subscribe_bus_handlers(self) -> None:
        self.bus.subscribe(WaterfallProgressEvent, self._on_waterfall_progress)
        self.bus.subscribe(WaterfallErrorEvent,    self._on_waterfall_error)
        self.bus.subscribe(WaterfallResultEvent,   self._on_waterfall_result)

    def _on_waterfall_progress(self, ev: WaterfallProgressEvent) -> None:
        self.update_status(ev.message)

    def _on_waterfall_error(self, ev: WaterfallErrorEvent) -> None:
        self.update_status(ev.message)
        self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")
        self._waterfall_running = False

    def _on_waterfall_result(self, ev: WaterfallResultEvent) -> None:
        self._apply_engine_state(ev.engine_state)
        self._update_rule_labels(ev.label_updates, ev.gate_label_updates)
        self._update_primary_scores(ev.primary_data)
        self._update_signal_rows(ev.all_signals)
        self._update_charts(ev)
        self._update_atr(ev.atr_val, ev.atr_tf)
        self._update_status_done(ev.status_text)
        self._waterfall_running = False
        self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")

    # ── State application ─────────────────────────────────────────────────────

    def _apply_engine_state(self, state: EngineState) -> None:
        self._engine_state = state

    # ── UI update helpers (called on main thread via bus drain) ───────────────

    def _update_rule_labels(self, label_updates: list, gate_label_updates: list) -> None:
        for idx, text, color in label_updates:
            if idx < len(self.rules_list):
                self.rules_list[idx]["signal_label"].configure(
                    text=text, text_color=color)
        for idx, text, color in gate_label_updates:
            if idx < len(self.gate_rules_list):
                self.gate_rules_list[idx]["signal_label"].configure(
                    text=text, text_color=color)

    def _update_primary_scores(self, primary_data: dict) -> None:
        if not primary_data:
            return
        for slot, lbl_asset, lbl_scores, lbl_entry, tf_menu in [
            ("tf1", self.lbl_sig_asset1, self.lbl_sig_scores1,
             self.lbl_sig_entry1, self.chart_tf1_menu),
            ("tf2", self.lbl_sig_asset2, self.lbl_sig_scores2,
             self.lbl_sig_entry2, self.chart_tf2_menu),
        ]:
            pd_slot = primary_data.get(slot)
            if pd_slot:
                lbl_asset.configure(
                    text=f"Asset: {pd_slot['asset']} | TF: {tf_menu.get()}")
                lbl_scores.configure(
                    text=f"M: {pd_slot['mtf']:.1f}% | S: {pd_slot['stf']:.1f}%")
                disp = pd_slot["display"]
                lbl_entry.configure(text=disp, text_color=_disp_color(disp))

    def _update_signal_rows(self, all_signals: dict) -> None:
        if not all_signals:
            return

        existing_keys = set(self._signal_rows.keys())
        new_keys = {
            (asset, tf)
            for asset, tf_data in all_signals.items()
            for tf in tf_data
        }

        for key in existing_keys - new_keys:
            self._signal_rows[key]["row"].destroy()
            del self._signal_rows[key]

        for asset, tf_data in all_signals.items():
            for tf, info in tf_data.items():
                key       = (asset, tf)
                disp      = info["display"]
                mtf       = info["mtf"]
                stf       = info["stf"]
                adx       = info["adx"]
                gate_bull = info.get("gate_bull", True)
                gate_bear = info.get("gate_bear", True)
                p_meta    = info.get("p_meta")   # B4: ML win-probability

                sig_color = _disp_color(disp)
                row_bg    = _disp_bg(disp)
                mtf_color = "#00ccff" if mtf > 0 else "#ff4444"
                stf_color = "#ffaa00" if stf > 0 else "#ff6666"

                if adx is None:
                    adx_text, adx_color = "— N/A", "#555555"
                elif adx:
                    adx_text, adx_color = "✅ Pass", "#26a69a"
                else:
                    adx_text, adx_color = "❌ Fail", "#6c757d"

                if gate_bull and gate_bear:
                    gate_text, gate_color = "🟩 Pass", "#28a745"
                elif not gate_bull and not gate_bear:
                    gate_text, gate_color = "🟥 Fail", "#dc3545"
                elif not gate_bull:
                    gate_text, gate_color = "🟥 Bull", "#dc3545"
                else:
                    gate_text, gate_color = "🟥 Bear", "#dc3545"

                if p_meta is None:
                    prob_text, prob_color = "—", "#555555"
                else:
                    prob_pct   = p_meta * 100
                    prob_text  = f"{prob_pct:.0f}%"
                    prob_color = "#28a745" if prob_pct >= 60 else (
                                 "#ffaa00" if prob_pct >= 45 else "#dc3545")

                # All values consumed by .configure() below. Stored per row so an
                # unchanged update can skip the (expensive) Tcl configure calls.
                state = (row_bg, disp, sig_color,
                         f"{mtf:+.1f}%", mtf_color,
                         f"{stf:+.1f}%", stf_color,
                         adx_text, adx_color,
                         gate_text, gate_color,
                         prob_text, prob_color)

                if key not in self._signal_rows:
                    row = ctk.CTkFrame(self.signals_scroll,
                                       fg_color=row_bg, corner_radius=6,
                                       border_width=1, border_color="#2a2a2a")
                    row.pack(fill="x", padx=4, pady=3)

                    lbl_asset = ctk.CTkLabel(
                        row, text=asset, width=110,
                        font=("Arial", 12, "bold"), text_color="#ffffff", anchor="w")
                    lbl_tf    = ctk.CTkLabel(
                        row, text=tf, width=55,
                        font=("Arial", 11), text_color="#aaaaaa")
                    lbl_disp  = ctk.CTkLabel(
                        row, text=disp, width=180,
                        font=("Arial", 12, "bold"), text_color=sig_color)
                    lbl_mtf   = ctk.CTkLabel(
                        row, text=f"{mtf:+.1f}%", width=85,
                        font=("Arial", 11), text_color=mtf_color)
                    lbl_stf   = ctk.CTkLabel(
                        row, text=f"{stf:+.1f}%", width=85,
                        font=("Arial", 11), text_color=stf_color)
                    lbl_adx   = ctk.CTkLabel(
                        row, text=adx_text, width=75,
                        font=("Arial", 11), text_color=adx_color)
                    lbl_gate  = ctk.CTkLabel(
                        row, text=gate_text, width=75,
                        font=("Arial", 11), text_color=gate_color)
                    lbl_size  = ctk.CTkLabel(
                        row, text="×—", width=65,
                        font=("Arial", 11), text_color="#aaaaaa")
                    lbl_prob  = ctk.CTkLabel(
                        row, text=prob_text, width=80,
                        font=("Arial", 11, "bold"), text_color=prob_color)

                    lbl_asset.pack(side="left", padx=6, pady=8)
                    lbl_tf   .pack(side="left", padx=4)
                    lbl_disp .pack(side="left", padx=6)
                    lbl_mtf  .pack(side="left", padx=4)
                    lbl_stf  .pack(side="left", padx=4)
                    lbl_adx  .pack(side="left", padx=4)
                    lbl_gate .pack(side="left", padx=4)
                    lbl_size .pack(side="left", padx=4)
                    lbl_prob .pack(side="left", padx=4)

                    self._signal_rows[key] = {
                        "row": row,
                        "disp": lbl_disp, "mtf": lbl_mtf,
                        "stf": lbl_stf,   "adx": lbl_adx,
                        "gate": lbl_gate, "size": lbl_size,
                        "prob": lbl_prob,
                        "state": state,
                    }
                else:
                    widgets = self._signal_rows[key]
                    if widgets.get("state") != state:
                        widgets["row"] .configure(fg_color=row_bg)
                        widgets["disp"].configure(text=disp,           text_color=sig_color)
                        widgets["mtf"] .configure(text=f"{mtf:+.1f}%", text_color=mtf_color)
                        widgets["stf"] .configure(text=f"{stf:+.1f}%", text_color=stf_color)
                        widgets["adx"] .configure(text=adx_text,        text_color=adx_color)
                        widgets["gate"].configure(text=gate_text,        text_color=gate_color)
                        widgets["prob"].configure(text=prob_text,        text_color=prob_color)
                        widgets["state"] = state

    @staticmethod
    def _chart_fingerprint(df, asset, limit, tf, threshold, trigger,
                           filter_op, filter_val):
        """Fingerprint of everything update_embedded_chart renders from.

        Returns None when it can't be computed, which the caller treats as
        "always redraw" so behavior is never lost on an unexpected df shape.
        """
        try:
            last = df.iloc[-1]
            return (asset, limit, tf, threshold, trigger, filter_op, filter_val,
                    len(df), str(last.get("Time")),
                    float(last.get("MTF_Score", 0.0)),
                    float(last.get("STF_Score", 0.0)),
                    int(last.get("ADX_State", 0)))
        except Exception:
            return None

    def _update_charts(self, ev: WaterfallResultEvent) -> None:
        if ev.chart_df1 is not None and not ev.chart_df1.empty:
            fp1 = self._chart_fingerprint(
                ev.chart_df1, ev.chart_asset, ev.limit, self.chart_tf1_menu.get(),
                ev.threshold_tf1, ev.trigger_tf1, ev.filter_tf1_op, ev.filter_tf1_val)
            if fp1 is None or fp1 != getattr(self, "_chart_fp1", None):
                self.update_embedded_chart(
                    ev.chart_df1, ev.chart_asset, ev.limit,
                    self.ax_mtf1, self.ax_stf1, self.fig1,
                    self.canvas1, self.chart_tf1_menu.get(),
                    threshold=ev.threshold_tf1, entry_trigger=ev.trigger_tf1,
                    filter_op=ev.filter_tf1_op,
                    filter_val=ev.filter_tf1_val)
                self._chart_fp1 = fp1
        if ev.chart_df2 is not None and not ev.chart_df2.empty:
            fp2 = self._chart_fingerprint(
                ev.chart_df2, ev.chart_asset, ev.limit, self.chart_tf2_menu.get(),
                ev.threshold_tf2, ev.trigger_tf2, ev.filter_tf2_op, ev.filter_tf2_val)
            if fp2 is None or fp2 != getattr(self, "_chart_fp2", None):
                self.update_embedded_chart(
                    ev.chart_df2, ev.chart_asset, ev.limit,
                    self.ax_mtf2, self.ax_stf2, self.fig2,
                    self.canvas2, self.chart_tf2_menu.get(),
                    threshold=ev.threshold_tf2, entry_trigger=ev.trigger_tf2,
                    filter_op=ev.filter_tf2_op,
                    filter_val=ev.filter_tf2_val)
                self._chart_fp2 = fp2

    def _update_atr(self, atr_val, atr_tf: str) -> None:
        if atr_val is None:
            return
        try:
            _atr_text = (f"{atr_val:.1f}" if atr_val >= 10
                         else f"{atr_val:.3f}" if atr_val >= 0.01
                         else f"{atr_val:.6f}")
            _atr_label = (f"{atr_tf}m · {_atr_text}"
                          if str(atr_tf) not in ("D", "W", "M") else
                          f"{atr_tf} · {_atr_text}")
            if hasattr(self, "atr_display"):
                self.atr_display.configure(text=_atr_label)
            if hasattr(self, "_st_atr"):
                self._st_atr.configure(text=_atr_text)
        except Exception:
            pass

    def _update_status_done(self, status_text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.update_status(f"{status_text}\n⏱️ Updated: {ts}")

    # ── App lifecycle ─────────────────────────────────────────────────────────

    # GC cadence (generational tiering). gc.disable() in __init__ means this is the
    # ONLY place cyclic garbage is collected, so every collect stays on the Tk thread.
    _GC_INTERVAL_MS = 2000   # base tick — unchanged from the current 2 s
    _GC_FULL_EVERY  = 10     # full collect every 10th tick (~20 s); young-gen on the rest

    def _collect_garbage(self):
        """Run cyclic GC on the main thread, then reschedule.

        With automatic GC disabled (see __init__), this is the only place cyclic
        garbage is collected — guaranteeing CTk Variable/Image finalizers always
        run on the Tk main thread and never crash a worker thread.

        Generational tiering: a cheap young-generation collect runs on every tick;
        a full (all-generations) collect runs every _GC_FULL_EVERY ticks to reclaim
        CTk cycles promoted to older generations. Both run on the main thread, so the
        crash-prevention invariant holds — a promoted cycle's finalizer is at most
        delayed by one full-collect interval, never moved off the Tk thread.
        """
        try:
            tick = getattr(self, "_gc_tick", 0) + 1
            self._gc_tick = tick
            if tick % self._GC_FULL_EVERY == 0:
                gc.collect()        # full: all generations (equivalent to gc.collect(2))
            else:
                gc.collect(0)       # young generation only — cheap, bounded cost
        finally:
            self._gc_after_id = self.after(self._GC_INTERVAL_MS, self._collect_garbage)

    def _on_closing(self):
        self.is_live = False
        if getattr(self, "_gc_after_id", None) is not None:
            try:
                self.after_cancel(self._gc_after_id)
            except Exception:
                pass
            self._gc_after_id = None
        self.bus.stop()
        if self._loop_after_id is not None:
            try:
                self.after_cancel(self._loop_after_id)
            except Exception:
                pass
        try:
            self._scanner_cancel_auto()
        except Exception:
            pass
        try:
            self.notifier.shutdown(wait=False)
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    from live_trading_app import LiveTradingApp
    app = LiveTradingApp()
    app.mainloop()
