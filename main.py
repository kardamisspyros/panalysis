import sys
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

import customtkinter as ctk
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

                    lbl_asset.pack(side="left", padx=6, pady=8)
                    lbl_tf   .pack(side="left", padx=4)
                    lbl_disp .pack(side="left", padx=6)
                    lbl_mtf  .pack(side="left", padx=4)
                    lbl_stf  .pack(side="left", padx=4)
                    lbl_adx  .pack(side="left", padx=4)
                    lbl_gate .pack(side="left", padx=4)

                    self._signal_rows[key] = {
                        "row": row,
                        "disp": lbl_disp, "mtf": lbl_mtf,
                        "stf": lbl_stf,   "adx": lbl_adx,
                        "gate": lbl_gate,
                    }
                else:
                    widgets = self._signal_rows[key]
                    widgets["row"] .configure(fg_color=row_bg)
                    widgets["disp"].configure(text=disp,           text_color=sig_color)
                    widgets["mtf"] .configure(text=f"{mtf:+.1f}%", text_color=mtf_color)
                    widgets["stf"] .configure(text=f"{stf:+.1f}%", text_color=stf_color)
                    widgets["adx"] .configure(text=adx_text,        text_color=adx_color)
                    widgets["gate"].configure(text=gate_text,        text_color=gate_color)

    def _update_charts(self, ev: WaterfallResultEvent) -> None:
        if ev.chart_df1 is not None and not ev.chart_df1.empty:
            self.update_embedded_chart(
                ev.chart_df1, ev.chart_asset, ev.limit,
                self.ax_mtf1, self.ax_stf1, self.fig1,
                self.canvas1, self.chart_tf1_menu.get(),
                threshold=ev.threshold_tf1, entry_trigger=ev.trigger_tf1,
                filter_op=ev.filter_tf1_op,
                filter_val=ev.filter_tf1_val)
        if ev.chart_df2 is not None and not ev.chart_df2.empty:
            self.update_embedded_chart(
                ev.chart_df2, ev.chart_asset, ev.limit,
                self.ax_mtf2, self.ax_stf2, self.fig2,
                self.canvas2, self.chart_tf2_menu.get(),
                threshold=ev.threshold_tf2, entry_trigger=ev.trigger_tf2,
                filter_op=ev.filter_tf2_op,
                filter_val=ev.filter_tf2_val)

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

    def _on_closing(self):
        self.is_live = False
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
