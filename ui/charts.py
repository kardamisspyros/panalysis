import logging
import os
import tempfile
import threading
import pandas as pd
import numpy as np
from datetime import datetime
from indicators import IndicatorFactory
from constants import TF_MINUTES, WARMUP_CANDLES
from quant_overlay import detect_signals_vec

logger = logging.getLogger("QuantBot.Charts")

_SCORE_INDICATORS = frozenset({"StochRSI"})


class ChartingMixin:
    # ─────────────────────────────────────────────────────────────────────────
    # Embedded Matplotlib chart (Live Dashboard)
    # ─────────────────────────────────────────────────────────────────────────
    def update_embedded_chart(self, df, asset, limit,
                              ax_mtf, ax_stf, fig, canvas, current_tf,
                              threshold=None, entry_trigger=None, filter_op=None, filter_val=None):
        ax_mtf.clear()
        ax_stf.clear()

        _ones = np.ones(len(df), dtype=int)
        gate_bull_col = df["Gate_Pass_Bull"].values if "Gate_Pass_Bull" in df.columns else (
            df["Gate_Pass"].values if "Gate_Pass" in df.columns else _ones)
        gate_bear_col = df["Gate_Pass_Bear"].values if "Gate_Pass_Bear" in df.columns else (
            df["Gate_Pass"].values if "Gate_Pass" in df.columns else _ones)
        colors = [
            "#28a745" if (s > 0 and a == 1 and gb == 1) else
            "#dc3545" if (s < 0 and a == 1 and gr == 1) else
            "#6c757d"
            for s, a, gb, gr in zip(df["MTF_Score"], df["ADX_State"], gate_bull_col, gate_bear_col)
        ]

        ax_mtf.step(df["Time"], df["MTF_Score"],
                    color="cyan", linewidth=0.8, alpha=0.6, where="post")
        ax_mtf.scatter(df["Time"], df["MTF_Score"],
                       c=colors, s=15, zorder=5)
        ax_mtf.axhline(0, color="white", linestyle="--", alpha=0.3)

        if threshold is None:
            try:
                threshold = int(self.threshold_tf1_entry.get())
            except Exception:
                threshold = 50
        thr = threshold
        ax_mtf.axhline( thr, color="orange", linestyle=":", alpha=0.6,
                        label=f"+{thr}% Bear Unlock")
        ax_mtf.axhline(-thr, color="orange", linestyle=":", alpha=0.6,
                        label=f"-{thr}% Bull Unlock")

        if entry_trigger is None:
            try:
                entry_trigger = float(self.trigger_tf1_entry.get())
            except Exception:
                entry_trigger = 0.0

        if entry_trigger > 0:
            ax_mtf.axhline( entry_trigger, color="cyan",    linestyle="--",
                            alpha=0.5, label=f"+{entry_trigger}% Bull Trigger")
            ax_mtf.axhline(-entry_trigger, color="magenta", linestyle="--",
                            alpha=0.5, label=f"-{entry_trigger}% Bear Trigger")

        ax_mtf.legend(loc="upper left", fontsize=7,
                      facecolor="#2b2b2b", labelcolor="white")
        ax_mtf.set_ylim(-110, 110)
        ax_mtf.set_title(
            f"Live MTF Sentiment: {asset}  "
            f"(last {limit} candles — TF: {current_tf})",
            color="white", fontsize=10)

        ax_stf.step(df["Time"], df["STF_Score"],
                    color="orange", linewidth=1.5, where="post")
        ax_stf.axhline(0, color="white", linestyle="--", alpha=0.3)

        # Use passed filter values, or read from UI if not provided
        if filter_op is None:
            filter_op = self.stf_filter_tf1_op.get()
        if filter_val is None:
            try:
                filter_val = float(self.stf_filter_tf1_val.get())
            except Exception:
                filter_val = 0.0

        if filter_op != "None":
            ax_stf.axhline( filter_val, color="#28a745", linestyle=":", alpha=0.5)
            ax_stf.axhline(-filter_val, color="#dc3545", linestyle=":", alpha=0.5)

        ax_stf.set_ylim(-110, 110)
        ax_stf.set_title(
            f"Live STF Sentiment (%) — [FILTER  TF: {current_tf}]",
            color="white", fontsize=10)

        for ax in (ax_mtf, ax_stf):
            ax.set_facecolor("#2b2b2b")
            ax.tick_params(colors="white", labelsize=8)
            ax.spines[:].set_color("#555555")
            ax.grid(True, color="#444444", linestyle="--", alpha=0.5)

        # Keep figure outer area dark so the white x-axis time labels are readable
        fig.patch.set_facecolor("#1e1e1e")

        fig.autofmt_xdate(rotation=35, ha="right")
        fig.subplots_adjust(hspace=0.12, bottom=0.14)
        canvas.draw_idle()

    # ─────────────────────────────────────────────────────────────────────────
    # Backtest entry points
    # ─────────────────────────────────────────────────────────────────────────
    def show_backtest_chart(self):
        self._launch_backtest(self.chart_tf1_menu.get())

    def show_backtest_chart_tf2(self):
        self._launch_backtest(self.chart_tf2_menu.get())

    def _launch_backtest(self, tf):
        assets = self.get_asset_list()
        if not assets or not self.rules_list:
            self.update_status(
                "❌ Need at least one asset and one rule for backtest.")
            return

        # Prevent concurrent backtests — disable buttons until this one finishes
        self.backtest_chart_btn_tf1.configure(state="disabled")
        self.backtest_chart_btn_tf2.configure(state="disabled")

        asset      = assets[0]
        entry_mode = self.entry_mode_menu.get()

        s_date = self.get_selected_date()
        try:
            limit = int(self.limit_entry.get())
        except Exception:
            limit = 500

        is_tf1    = (tf == self.chart_tf1_menu.get())
        scope_tag = "TF1" if is_tf1 else "TF2"
        try:
            threshold = int(
                self.threshold_tf1_entry.get() if is_tf1
                else self.threshold_tf2_entry.get())
            if not (1 <= threshold <= 100):
                threshold = 50
        except Exception:
            threshold = 50

        try:
            entry_trigger = float(
                self.trigger_tf1_entry.get() if is_tf1
                else self.trigger_tf2_entry.get())
        except Exception:
            entry_trigger = 0.0

        # Get the appropriate filter for this TF
        if is_tf1:
            filter_op  = self.stf_filter_tf1_op.get()
            try:
                filter_val = float(self.stf_filter_tf1_val.get())
            except Exception:
                filter_val = 0.0
        else:
            filter_op  = self.stf_filter_tf2_op.get()
            try:
                filter_val = float(self.stf_filter_tf2_val.get())
            except Exception:
                filter_val = 0.0

        # Snapshot all Tkinter widget values on the main thread (thread-safety).
        rules_snapshot = []
        for rule in self.rules_list:
            live_widget = rule.get("live")
            rules_snapshot.append({
                "active": rule["active"].get(),
                "tf":     rule["tf"].get(),
                "ind":    rule["ind"].get(),
                "params": rule["params"].get(),
                "op":     rule["op"].get(),
                "val":    rule["val"].get(),
                "logic":  rule["logic"].get(),
                "locked": rule["locked"].get(),
                "live":   live_widget.get() if live_widget is not None else 0,
                "scope":  rule["scope"].get() if "scope" in rule else "BOTH",
                "gate":   0,
                "gate_tf": "5",
            })
        for rule in self.gate_rules_list:
            rules_snapshot.append({
                "active":    rule["active"].get(),
                "tf":        rule["tf"].get(),
                "ind":       rule["ind"].get(),
                "params":    rule["params"].get(),
                "op":        rule["op"].get(),
                "val":       rule["val"].get(),
                "logic":     rule["logic"].get(),
                "locked":    0,
                "gate":      1,
                "gate_tf":   rule["gate_tf"].get(),
                "direction": rule["direction"].get() if "direction" in rule else "BOTH",
            })

        self.update_status(
            f"⏳ Loading {limit} candles from {s_date}  (TF: {tf})...")
        logger.info("Backtest start: %s [%s] from %s", asset, tf, s_date)

        t = threading.Thread(
            target=self._backtest_worker,
            args=(asset, tf, entry_mode, filter_op, filter_val,
                  s_date, limit, threshold, entry_trigger, rules_snapshot,
                  scope_tag),
            daemon=True,
        )
        t.start()

    # ─────────────────────────────────────────────────────────────────────────
    # Core backtest worker
    # ─────────────────────────────────────────────────────────────────────────
    def _backtest_worker(self, asset, tf, entry_mode, filter_op, filter_val,
                         s_date, limit, threshold, entry_trigger, rules_snapshot,
                         scope_tag="BOTH"):
        import plotly.graph_objects as go  # lazy: only on-demand backtest charts need plotly
        from plotly.subplots import make_subplots
        tf_minutes     = TF_MINUTES.get(tf, 60)
        buffer_minutes = tf_minutes * WARMUP_CANDLES

        try:
            from datetime import timedelta
            fmt       = "%Y-%m-%d %H:%M" if len(s_date) > 10 else "%Y-%m-%d"
            start_dt  = datetime.strptime(s_date, fmt)
            buf_start = start_dt - timedelta(minutes=buffer_minutes)
            buf_str   = buf_start.strftime("%Y-%m-%d %H:%M")
        except Exception as e:
            self.after(0, self.update_status, f"❌ Date error: {e}")
            self.after(0, lambda: self.backtest_chart_btn_tf1.configure(state="normal"))
            self.after(0, lambda: self.backtest_chart_btn_tf2.configure(state="normal"))
            return

        try:
            fetch_limit = limit + WARMUP_CANDLES

            # Collect MTF timeframes needed (scoring rules + gate rules targeting this TF)
            mtf_tfs_needed = set()
            for rule in rules_snapshot:
                if rule["active"] == 0:
                    continue
                if rule.get("gate") == 1:
                    # Gate rule — include its TF only if it targets this backtest TF
                    if rule.get("gate_tf") == tf and rule["tf"] != tf:
                        mtf_tfs_needed.add(rule["tf"])
                    continue
                if rule["locked"] == 1 and rule["tf"] != tf:
                    continue
                rule_tf = rule["tf"]
                if rule_tf != tf:
                    mtf_tfs_needed.add(rule_tf)

            all_requests = [(asset, tf, fetch_limit, buf_str)]
            for rtf in mtf_tfs_needed:
                rtf_minutes = TF_MINUTES.get(rtf, tf_minutes)
                # Each higher TF needs WARMUP_CANDLES candles of *its own* history
                # before start_dt so that EWM-based indicators (MACD, RSI, ADX…)
                # are fully converged at the first visible candle.
                # Using the base-TF buffer (e.g. 250 TF:1 minutes) only gives ~4
                # TF:60 warmup candles — far too few for MACD(26) which needs ~78.
                # Trading-calendar safety factor: the contiguous-time conversion
                # (limit * tf_minutes / rtf_minutes) is exact for 24/7 crypto but
                # under-counts for stocks — 1000 daily stock bars span ~200
                # calendar weeks (5 trading days/week), not 143. Without it the
                # higher-TF series ends months before the chart does and
                # merge_asof+ffill paints a fake flat line at the right edge.
                _cal = 1.5
                rtf_buf_start = start_dt - timedelta(minutes=rtf_minutes * WARMUP_CANDLES * _cal)
                rtf_buf_str   = rtf_buf_start.strftime("%Y-%m-%d %H:%M")
                rtf_needed    = (int(np.ceil(WARMUP_CANDLES * _cal))
                                 + int(np.ceil(limit * tf_minutes / rtf_minutes * _cal))
                                 + 10)
                all_requests.append((asset, rtf, rtf_needed, rtf_buf_str))

            batch_data = self.bridge.get_prices_batch(all_requests)
            df = batch_data.get((asset, tf), pd.DataFrame())

            if df.empty:
                self.after(0, self.update_status, "❌ No data found for backtest.")
                return

            df = df.sort_values("Time").reset_index(drop=True)

            # ── Score base TF via helper ──────────────────────────────────────────
            df, wants_bull_arr, wants_bear_arr, active_rules_data = \
                self._compute_backtest_signals(
                    df, asset, batch_data, rules_snapshot, tf,
                    entry_mode, filter_op, filter_val, entry_trigger,
                    scope_tag=scope_tag)

            n          = len(df)
            mtf_scores = df["MTF_Score"].values
            stf_scores = df["STF_Score"].values if "STF_Score" in df.columns else np.zeros(n)

            # ── One-shot signal firing ────────────────────────────────────────────
            bull_signals    = np.zeros(n, dtype=bool)
            bear_signals    = np.zeros(n, dtype=bool)
            bull_can_fire   = True
            bear_can_fire   = True
            trade_state     = "NONE"     # "NONE" / "IN_BULL" / "IN_BEAR"

            for i in range(n):
                if mtf_scores[i] <= 0 and trade_state != "IN_BULL":
                    bull_can_fire = True
                if mtf_scores[i] >= 0 and trade_state != "IN_BEAR":
                    bear_can_fire = True

                w_bull = bool(wants_bull_arr[i])
                w_bear = bool(wants_bear_arr[i])

                if w_bull and bull_can_fire:
                    bull_signals[i] = True
                    bull_can_fire   = False
                    trade_state     = "IN_BULL"
                elif w_bear and bear_can_fire:
                    bear_signals[i] = True
                    bear_can_fire   = False
                    trade_state     = "IN_BEAR"

            df["Bull_Signal"] = bull_signals
            df["Bear_Signal"] = bear_signals

            # Trim to requested range — ensure proper datetime type before filter
            df["Time"] = pd.to_datetime(df["Time"])
            df = df[df["Time"] >= pd.Timestamp(start_dt)].head(limit).reset_index(drop=True)
            if df.empty:
                self.after(0, self.update_status,
                           "⚠️ Buffer did not reach the selected start date.")
                return

            b_pts = df[df["Bull_Signal"]]
            s_pts = df[df["Bear_Signal"]]

            # ── Plotly chart ────────────────────────────────────────────────────────────────────────────────────
            # Classify active indicators: price overlays (row 1) vs oscillator panels
            _PRICE_OVERLAY_INDS = frozenset({"EMA", "PSAR"})

            _OV_COLORS = ["#ff9800", "#e040fb", "#00bcd4", "#8bc34a",
                          "#f48fb1", "#80deea", "#ffcc02", "#a5d6a7"]
            _OS_COLORS = ["#17a2b8", "#ff9800", "#e040fb", "#ab47bc",
                          "#26a69a", "#ef5350", "#66bb6a", "#ffa726"]

            overlay_list = []   # (col, label, color) for row-1 overlays
            osc_map      = {}   # col_stf -> {ind_name, label, base_col, extra, color}

            for _r in active_rules_data:
                if _r.get("filtered") or _r.get("no_data"):
                    continue
                _ind  = _r.get("ind_name", "")
                _cs   = _r.get("col_stf", "")
                _cm   = _r.get("col_mtf", _cs)
                if not _cs or _cs not in df.columns:
                    continue
                if _ind in _PRICE_OVERLAY_INDS:
                    if not any(e[0] == _cs for e in overlay_list):
                        overlay_list.append(
                            (_cs, _cs, _OV_COLORS[len(overlay_list) % len(_OV_COLORS)]))
                else:
                    if _cs not in osc_map:
                        osc_map[_cs] = {
                            "ind_name": _ind, "label": _cs, "base_col": _cs,
                            "extra": [],
                            "color": _OS_COLORS[len(osc_map) % len(_OS_COLORS)],
                        }
                    if _cm != _cs and _cm in df.columns and _cm not in osc_map[_cs]["extra"]:
                        osc_map[_cs]["extra"].append(_cm)

            osc_list = list(osc_map.values())
            n_osc    = len(osc_list)
            gate_row = 2 + n_osc
            n_rows   = gate_row

            if n_osc == 0:
                _heights = [0.62, 0.38]
            else:
                _ph = 0.38
                _gh = max(0.08, 0.12 - 0.01 * max(0, n_osc - 2))
                _oh = (1.0 - _ph - _gh) / n_osc
                _heights = [_ph] + [_oh] * n_osc + [_gh]

            _sub_titles = (
                [f"Backtest & Signals: {asset} (TF: {tf}) | {entry_mode}"]
                + [_g["label"] for _g in osc_list]
                + ["Gate — [GATE]"]
            )

            fig = make_subplots(
                rows=n_rows, cols=1, shared_xaxes=True,
                row_heights=_heights,
                vertical_spacing=0.03,
                subplot_titles=_sub_titles,
            )

            # ── Row 1: Candlesticks ────────────────────────────────────────────────────
            fig.add_trace(go.Candlestick(
                x=df["Time"], open=df["Open"], high=df["High"],
                low=df["Low"],  close=df["Close"], name="Price"),
                row=1, col=1)

            # ── Row 1: Price-scale overlays (EMA, PSAR, ...) ───────────────────────────
            for _col, _lbl, _clr in overlay_list:
                fig.add_trace(go.Scattergl(
                    x=df["Time"], y=df[_col], mode="lines",
                    name=_lbl, line=dict(color=_clr, width=1.5)),
                    row=1, col=1)

            # ── Row 1: Entry signals ────────────────────────────────────────────────────────────────────
            # Dynamic gap: half the median candle range so arrows sit just
            # outside the wick regardless of the asset's absolute price level.
            hl_gap = (df["High"] - df["Low"]).median() * 0.5

            fig.add_trace(go.Scattergl(
                x=b_pts["Time"], y=b_pts["Low"] - hl_gap, mode="markers",
                marker=dict(symbol="triangle-up",   size=14, color="#00ff00"),
                name="BULL ENTRY"), row=1, col=1)

            fig.add_trace(go.Scattergl(
                x=s_pts["Time"], y=s_pts["High"] + hl_gap, mode="markers",
                marker=dict(symbol="triangle-down", size=14, color="#ff0000"),
                name="BEAR ENTRY"), row=1, col=1)

            # ── Oscillator rows ───────────────────────────────────────────────────────────────────────────────────
            _ZERO_LINE_INDS = frozenset({
                "MACD", "MACD_Hist", "DI_Diff", "DI_Diff_MA", "Aroon_Diff",
                "SMA_Direction", "EMA_Direction", "PSAR_Trend", "RSI_Bounce", "ADX_Surge", "ADX_Drop",
            })
            _REF_LINES = {
                "RSI":        [(70, "red", "dot"), (30, "green", "dot")],
                "RSI_SMA":    [(70, "red", "dot"), (30, "green", "dot")],
                "CCI":        [(100, "red", "dot"), (-100, "green", "dot")],
                "ADX":        [(20, "gray", "dot")],
                "Aroon_Up":   [(70, "gray", "dot")],
                "Aroon_Down": [(30, "gray", "dot")],
                "StochRSI":   [(1,  "red", "dot"), (-1, "green", "dot")],
            }

            for _i, _g in enumerate(osc_list):
                _osc_row = _i + 2
                _clr     = _g["color"]
                _col_s   = _g["base_col"]
                _ind     = _g["ind_name"]

                if _ind == "MACD_Hist":
                    _vals  = df[_col_s].fillna(0)
                    _bclrs = ["#00c853" if v >= 0 else "#ff1744" for v in _vals]
                    fig.add_trace(go.Bar(
                        x=df["Time"], y=_vals, name=_col_s,
                        marker_color=_bclrs, opacity=0.75),
                        row=_osc_row, col=1)
                else:
                    fig.add_trace(go.Scattergl(
                        x=df["Time"], y=df[_col_s], mode="lines",
                        name=_col_s, line=dict(color=_clr, width=1.5, shape="hv")),
                        row=_osc_row, col=1)

                if _ind == "MACD":
                    _sig_col = _col_s.replace("MACD_", "MACD_Signal_")
                    if _sig_col in df.columns:
                        fig.add_trace(go.Scattergl(
                            x=df["Time"], y=df[_sig_col], mode="lines",
                            name=_sig_col,
                            line=dict(color="#ff9800", width=1, dash="dot", shape="hv")),
                            row=_osc_row, col=1)

                for _ex in _g["extra"]:
                    fig.add_trace(go.Scattergl(
                        x=df["Time"], y=df[_ex], mode="lines",
                        name=_ex, line=dict(color=_clr, width=1, dash="dash", shape="hv")),
                        row=_osc_row, col=1)

                if _ind in _ZERO_LINE_INDS:
                    fig.add_hline(y=0, line_dash="dash", line_color="white",
                                  opacity=0.3, row=_osc_row, col=1)

                for _yv, _lc, _ld in _REF_LINES.get(_ind, []):
                    fig.add_hline(y=_yv, line_dash=_ld, line_color=_lc,
                                  opacity=0.4, row=_osc_row, col=1)

            # ── Gate row ──────────────────────────────────────────────────────────────────────────────────────────────────────────
            fig.add_trace(go.Scattergl(
                x=df["Time"], y=df["Gate_Pass_Bull"] * 100, mode="lines",
                name="Gate Bull", line=dict(width=0),
                fill="tozeroy", fillcolor="rgba(40,167,69,0.2)",
                hoverinfo="skip"), row=gate_row, col=1)
            fig.add_trace(go.Scattergl(
                x=df["Time"], y=df["Gate_Pass_Bear"] * -100, mode="lines",
                name="Gate Bear", line=dict(width=0),
                fill="tozeroy", fillcolor="rgba(220,53,69,0.2)",
                hoverinfo="skip"), row=gate_row, col=1)
            fig.add_hline(y=0, line_dash="dot", line_color="orange",
                          opacity=0.4, row=gate_row, col=1)

            has_gate_rules = any(
                r.get("gate") == 1 and r.get("gate_tf") == tf
                for r in rules_snapshot if r["active"] == 1
            )
            if not has_gate_rules:
                fig.add_annotation(
                    text="No Gate rules defined for this TF",
                    xref="paper", yref="paper", x=0.5, y=0.02,
                    showarrow=False, font=dict(color="#888888", size=11))

            # ── Layout & y-axis ranges ────────────────────────────────────────────────────────────────────────
            _0_100_INDS = frozenset({
                "RSI", "RSI_SMA", "ADX", "DI_plus", "DI_minus",
                "Aroon_Up", "Aroon_Down",
            })
            _DIR_INDS   = frozenset({
                "SMA_Direction", "EMA_Direction", "PSAR_Trend", "RSI_Bounce", "ADX_Surge", "ADX_Drop",
            })
            _PM100_INDS = frozenset({"DI_Diff", "Aroon_Diff", "DI_Diff_MA"})
            _PM200_INDS = frozenset({"CCI"})
            _STOCH_INDS = frozenset({"StochRSI"})

            fig.update_layout(
                title=f"Visual Backtest: {asset} (TF: {tf})  Threshold: ±{threshold}%",
                template="plotly_dark",
                height=max(800, 280 + n_osc * 180),
                xaxis_rangeslider_visible=False,
                barmode="relative",
                plot_bgcolor="#1a1a2e",
            )

            for _i, _g in enumerate(osc_list):
                _osc_row = _i + 2
                _ind     = _g["ind_name"]
                if   _ind in _0_100_INDS:  fig.update_yaxes(range=[0,    105], row=_osc_row, col=1)
                elif _ind in _DIR_INDS:    fig.update_yaxes(range=[-1.5, 1.5], row=_osc_row, col=1)
                elif _ind in _PM100_INDS:  fig.update_yaxes(range=[-105, 105], row=_osc_row, col=1)
                elif _ind in _PM200_INDS:  fig.update_yaxes(range=[-250, 250], row=_osc_row, col=1)
                elif _ind in _STOCH_INDS:  fig.update_yaxes(range=[-2.2, 2.2], row=_osc_row, col=1)

            fig.update_yaxes(title_text="Gate", range=[-110, 110], row=gate_row, col=1)

            # Price chart (row=1): semi-transparent black grid creates distinct box cells
            fig.update_xaxes(
                showgrid=True,
                gridcolor="rgba(0,0,0,0.3)",
                gridwidth=1,
                griddash="solid",
                row=1, col=1,
            )
            fig.update_yaxes(
                showgrid=True,
                gridcolor="rgba(0,0,0,0.3)",
                gridwidth=1,
                griddash="solid",
                row=1, col=1,
            )

            if not df.empty:
                x_start = df["Time"].iloc[0].isoformat()
                x_end   = df["Time"].iloc[-1].isoformat()
                fig.update_xaxes(range=[x_start, x_end], type="date")

            status_msg = (
                f"✅ Backtest done: {asset} [{tf}]  |  "
                f"{len(b_pts)} Bull, {len(s_pts)} Bear"
            )
            logger.info("Backtest complete: %s [%s] bulls=%d bears=%d",
                        asset, tf, len(b_pts), len(s_pts))

            self.after(0, self.update_status, status_msg)

            # Write the HTML file in the worker thread (heavy serialization work
            # stays off the main thread). Then schedule a lightweight os.startfile()
            # on the main thread — it's non-blocking and COM-initialized there.
            # This avoids two known pitfalls on Windows:
            #   - fig.show() from worker thread: COM apartment not initialized
            #   - fig.show() from main thread: blocks Tkinter while serializing HTML
            fd, html_path = tempfile.mkstemp(
                suffix=".html", prefix=f"backtest_{asset}_{tf}_")
            os.close(fd)
            fig.write_html(html_path, include_plotlyjs="cdn", full_html=True)

            def _open_browser(p=html_path):
                try:
                    os.startfile(p)
                except Exception as ex:
                    logger.error("Browser open failed: %s", ex)
                    self.update_status(f"❌ Could not open chart: {ex}")

            self.after(0, _open_browser)

        except Exception as e:
            logger.exception("Backtest worker crashed")
            self.after(0, self.update_status, f"❌ Backtest error: {str(e)}")

        finally:
            # Always re-enable the backtest buttons regardless of outcome
            self.after(0, lambda: self.backtest_chart_btn_tf1.configure(state="normal"))
            self.after(0, lambda: self.backtest_chart_btn_tf2.configure(state="normal"))

    # ─────────────────────────────────────────────────────────────────────────
    # Shared scoring helper — used by _backtest_worker for base TF and tf_other
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_backtest_signals(self, df, asset, batch_data, rules_snapshot,
                                   tf, entry_mode, filter_op, filter_val,
                                   entry_trigger, scope_tag="BOTH"):
        """Score one TF perspective on df using rules_snapshot.
        Returns (df, wants_bull_arr, wants_bear_arr, active_rules_data).
        df is modified in place (indicator/score columns added).
        """
        active_rules_data = []
        _last_dir_logic   = None
        _last_adx_logic   = None

        for rule in rules_snapshot:
            if rule["active"] == 0 or rule.get("gate") == 1:
                continue
            ind_name = rule["ind"]
            is_adx   = ind_name.startswith("ADX")
            logic_op = rule.get("logic", "AND")

            if rule["locked"] == 1 and rule["tf"] != tf:
                if logic_op == "OR":
                    active_rules_data.append({"filtered": True, "is_adx": is_adx, "logic": "OR"})
                    if is_adx: _last_adx_logic = "OR"
                    else:      _last_dir_logic = "OR"
                else:
                    if is_adx and _last_adx_logic == "OR":
                        active_rules_data.append({"filtered": True, "is_adx": True,  "logic": "AND"})
                        _last_adx_logic = "AND"
                    elif not is_adx and _last_dir_logic == "OR":
                        active_rules_data.append({"filtered": True, "is_adx": False, "logic": "AND"})
                        _last_dir_logic = "AND"
                continue

            rule_tf      = rule["tf"]
            params       = rule["params"]
            is_live_rule = rule.get("live", 0) == 1
            df, col_stf = self._add_indicators_rs(df, ind_name, params, "Close", asset, tf, None)

            _no_data = False
            chart_tf_minutes = TF_MINUTES.get(tf, 1440)
            if rule_tf == tf:
                col_mtf = col_stf
            else:
                df_mtf = batch_data.get((asset, rule_tf), pd.DataFrame())
                if not df_mtf.empty:
                    df_mtf = df_mtf.sort_values("Time").reset_index(drop=True)
                    df_mtf, orig_col = self._add_indicators_rs(df_mtf, ind_name, params, "Close", asset, rule_tf, None)
                    live_suffix = "_live" if is_live_rule else ""
                    col_mtf = f"{orig_col}_{rule_tf}{live_suffix}"
                    df_mtf.rename(columns={orig_col: col_mtf}, inplace=True)
                    rule_tf_minutes = TF_MINUTES.get(rule_tf, 60)
                    is_intraday_cross = (rule_tf_minutes < 1440 and chart_tf_minutes >= 1440)
                    df_sub = df_mtf[["Time", col_mtf]].dropna().copy()
                    if is_intraday_cross:
                        # Shift sub-bar by its own TF, then merge at end-of-day anchor
                        # so a daily bar at 00:00 sees all sub-bars that closed that day.
                        df_sub["Time"] = df_sub["Time"] + pd.to_timedelta(rule_tf_minutes, unit="m")
                        df_eod = df.copy()
                        df_eod["_t"] = df_eod["Time"]
                        df_eod["Time"] = df_eod["Time"] + pd.to_timedelta(chart_tf_minutes - 1, unit="m")
                        df_eod = pd.merge_asof(df_eod.sort_values("Time"),
                                               df_sub.sort_values("Time"),
                                               on="Time", direction="backward")
                        df_eod["Time"] = df_eod["_t"]
                        df = df_eod.drop(columns=["_t"])
                    else:
                        df_sub["Time"] = df_sub["Time"] + pd.to_timedelta(rule_tf_minutes, unit="m")
                        df = pd.merge_asof(df.sort_values("Time"), df_sub,
                                           on="Time", direction="backward")
                    df[col_mtf] = df[col_mtf].ffill()
                else:
                    col_mtf = f"{ind_name}_{rule_tf}_err"
                    df[col_mtf] = 0
                    _no_data = True  # exclude from denominator (matches get_sentiment_score)

            _v = rule["val"]
            active_rules_data.append({
                "filtered": False,
                "no_data": _no_data,
                "col_stf": col_stf, "col_mtf": col_mtf,
                "target": float(_v) if str(_v).strip() else 0.0,
                "op": rule["op"], "is_adx": is_adx, "logic": logic_op,
                "rule_tf": rule_tf,
                "ind_name": ind_name,
                "scope": rule.get("scope", "BOTH"),
                "live": rule.get("live", 0),
                "same_tf": (rule_tf == tf),
                "intraday_cross_tf": (rule_tf != tf
                                      and TF_MINUTES.get(rule_tf, 60) < 1440
                                      and chart_tf_minutes >= 1440),
            })
            if is_adx: _last_adx_logic = logic_op
            else:      _last_dir_logic = logic_op

        n             = len(df)
        dir_arrays    = []
        adx_arrays    = []
        has_real_adx  = False

        for r in active_rules_data:
            nd = r.get("no_data", False)
            if r.get("filtered"):
                fa = np.zeros(n, dtype=bool)
                ow = np.ones(n, dtype=float)
                if r["is_adx"]: adx_arrays.append((fa, r["logic"]))
                else:           dir_arrays.append((fa, fa, fa, fa, r["logic"], r.get("rule_tf", tf), nd, False, ow, ow))
                continue
            stf_arr = df[r["col_stf"]].values.astype(float)
            mtf_arr = df[r["col_mtf"]].values.astype(float)
            if n >= 2 and not r.get("live", 0):
                stf_arr = stf_arr.copy()
                stf_arr[-1] = stf_arr[-2]
                if r.get("same_tf"):
                    mtf_arr = stf_arr
                elif r.get("intraday_cross_tf"):
                    mtf_arr = mtf_arr.copy()
                    mtf_arr[-1] = mtf_arr[-2]
            target, op = r["target"], r["op"]
            is_score = r.get("ind_name", "") in _SCORE_INDICATORS
            if is_score:
                stf_met  = np.where(stf_arr > 0, stf_arr, 0.0)
                stf_opp_ = np.where(stf_arr < 0, -stf_arr, 0.0)
                mtf_met  = np.where(mtf_arr > 0, mtf_arr, 0.0)
                mtf_opp_ = np.where(mtf_arr < 0, -mtf_arr, 0.0)
            elif op == ">":
                stf_met = stf_arr > target;   stf_opp_ = stf_arr < target
                mtf_met = mtf_arr > target;   mtf_opp_ = mtf_arr < target
            elif op == "<":
                stf_met = stf_arr < target;   stf_opp_ = stf_arr > target
                mtf_met = mtf_arr < target;   mtf_opp_ = mtf_arr > target
            else:
                t = round(target, 2)
                stf_met  = np.round(stf_arr, 2) == t;  stf_opp_ = np.round(stf_arr, 2) != t
                mtf_met  = np.round(mtf_arr, 2) == t;  mtf_opp_ = np.round(mtf_arr, 2) != t
            # Exclude from STF: MTF-only scope, or wrong TF tag for the current backtest
            _scope   = r.get("scope", "BOTH")
            stf_excl = _scope == "MTF" or (
                scope_tag != "BOTH" and _scope not in ("BOTH", scope_tag)
            )
            if stf_excl:
                stf_met  = np.zeros(n, dtype=float)
                stf_opp_ = np.zeros(n, dtype=float)
            # Weight per candle: abs(score) for score-based, 1 for regular, 0 if STF-excluded
            if is_score:
                stf_w = (np.asarray(stf_met) + np.asarray(stf_opp_)).astype(float)
                mtf_w = (np.asarray(mtf_met) + np.asarray(mtf_opp_)).astype(float)
            else:
                stf_w = np.zeros(n, dtype=float) if stf_excl else np.ones(n, dtype=float)
                mtf_w = np.ones(n, dtype=float)
            if r["is_adx"]:
                adx_arrays.append((mtf_met, r["logic"]))
                has_real_adx = True
            else:
                dir_arrays.append((stf_met, stf_opp_, mtf_met, mtf_opp_, r["logic"], r.get("rule_tf", tf), nd, stf_excl, stf_w, mtf_w))

        adx_strong = np.ones(n, dtype=bool)
        if has_real_adx:
            i = 0
            while i < len(adx_arrays):
                am, lop = adx_arrays[i]
                if lop == "OR" and i + 1 < len(adx_arrays):
                    nam, _ = adx_arrays[i + 1]; am = am | nam; i += 2
                else:
                    i += 1
                adx_strong &= am

        stf_bull_grp, stf_opp_grp = [], []
        mtf_bull_grp, mtf_opp_grp = [], []
        stf_w_grp,    mtf_w_grp   = [], []
        group_tfs = []
        group_no_data = []
        group_stf_excl = []
        i = 0
        while i < len(dir_arrays):
            sb, so, mb, mo, lop, rtf, nd, se, sw, mw = dir_arrays[i]
            if lop == "OR" and i + 1 < len(dir_arrays):
                nsb, nso, nmb, nmo, _, _, nnd, nse, nsw, nmw = dir_arrays[i + 1]
                sb = np.maximum(np.asarray(sb, dtype=float), np.asarray(nsb, dtype=float))
                so = np.maximum(np.asarray(so, dtype=float), np.asarray(nso, dtype=float))
                mb = np.maximum(np.asarray(mb, dtype=float), np.asarray(nmb, dtype=float))
                mo = np.maximum(np.asarray(mo, dtype=float), np.asarray(nmo, dtype=float))
                sw = np.maximum(sw, nsw)
                mw = np.maximum(mw, nmw)
                nd = nd and nnd  # group has data if at least one OR member has data
                se = se and nse  # STF-excluded only if BOTH OR members are excluded
                i += 2
            else:
                i += 1
            stf_bull_grp.append(sb); stf_opp_grp.append(so)
            mtf_bull_grp.append(mb); mtf_opp_grp.append(mo)
            stf_w_grp.append(sw);    mtf_w_grp.append(mw)
            group_tfs.append(rtf)
            group_no_data.append(nd)
            group_stf_excl.append(se)

        # Exclude groups with no MTF data from denominator (matches get_sentiment_score)
        valid_idx     = [i for i, nd in enumerate(group_no_data) if not nd]
        stf_valid_idx = [i for i in valid_idx if not group_stf_excl[i]]
        dir_rules_count = len(valid_idx)   # kept for entry-mode guard
        stf_dir_count   = len(stf_valid_idx)  # kept for STF guard
        if dir_rules_count > 0:
            mtf_bull_sum = np.sum([mtf_bull_grp[i] for i in valid_idx], axis=0).astype(float)
            mtf_opp_sum  = np.sum([mtf_opp_grp[i]  for i in valid_idx], axis=0).astype(float)
            mtf_total    = np.sum([mtf_w_grp[i]     for i in valid_idx], axis=0).astype(float)
        else:
            mtf_bull_sum = mtf_opp_sum = mtf_total = np.zeros(n)
        if stf_dir_count > 0:
            stf_bull_sum = np.sum([stf_bull_grp[i] for i in stf_valid_idx], axis=0).astype(float)
            stf_opp_sum  = np.sum([stf_opp_grp[i]  for i in stf_valid_idx], axis=0).astype(float)
            stf_total    = np.sum([stf_w_grp[i]     for i in stf_valid_idx], axis=0).astype(float)
        else:
            stf_bull_sum = stf_opp_sum = stf_total = np.zeros(n)

        df["STF_Score"] = 0.0
        df["MTF_Score"] = 0.0
        if stf_dir_count > 0:
            df["STF_Score"] = np.where(stf_total > 0,
                                       (stf_bull_sum - stf_opp_sum) / stf_total * 100, 0.0)
        if dir_rules_count > 0:
            _tw = getattr(self, "_active_tf_weights", None)
            valid_group_tfs = [group_tfs[i] for i in valid_idx]
            if _tw and valid_group_tfs:
                from collections import defaultdict
                _tf_bull: dict = defaultdict(list)
                _tf_opp:  dict = defaultdict(list)
                _tf_w:    dict = defaultdict(list)
                for _gt, _mb, _mo, _mw in zip(valid_group_tfs,
                                               [mtf_bull_grp[i] for i in valid_idx],
                                               [mtf_opp_grp[i]  for i in valid_idx],
                                               [mtf_w_grp[i]    for i in valid_idx]):
                    _tf_bull[_gt].append(_mb.astype(float))
                    _tf_opp[_gt].append(_mo.astype(float))
                    _tf_w[_gt].append(_mw.astype(float))
                _tw_total = sum(_tw.get(t, 0.0) for t in _tf_bull)
                if _tw_total <= 0:
                    df["MTF_Score"] = np.where(mtf_total > 0,
                                               (mtf_bull_sum - mtf_opp_sum) / mtf_total * 100, 0.0)
                else:
                    _wtd = np.zeros(n, dtype=float)
                    for _gt in _tf_bull:
                        _w_norm  = _tw.get(_gt, 0.0) / _tw_total
                        _t_total = np.sum(_tf_w[_gt], axis=0).astype(float)
                        _tf_avg  = np.where(_t_total > 0,
                                            (np.sum(_tf_bull[_gt], axis=0) - np.sum(_tf_opp[_gt], axis=0)) / _t_total,
                                            0.0)
                        _wtd    += _w_norm * _tf_avg
                    df["MTF_Score"] = _wtd * 100
            else:
                df["MTF_Score"] = np.where(mtf_total > 0,
                                           (mtf_bull_sum - mtf_opp_sum) / mtf_total * 100, 0.0)
        df["ADX_State"] = adx_strong.astype(int)

        # Gate rules
        bull_gate_arrs, bear_gate_arrs = [], []
        for rule in rules_snapshot:
            if rule["active"] == 0 or rule.get("gate") != 1:
                continue
            if rule.get("gate_tf") != tf:
                continue
            dir_val  = rule.get("direction", "BOTH")
            logic_op = rule.get("logic", "AND")
            ind_name = rule["ind"]
            rule_tf  = rule["tf"]
            _v2      = rule["val"]
            target   = float(_v2) if str(_v2).strip() else 0.0
            op       = rule["op"]

            if rule_tf == tf:
                df, col_g = self._add_indicators_rs(df, ind_name, rule["params"], "Close", asset, tf, None)
                gate_arr  = df[col_g].values.astype(float)
                if n >= 2:
                    gate_arr = gate_arr.copy()
                    gate_arr[-1] = gate_arr[-2]
            else:
                df_g = batch_data.get((asset, rule_tf), pd.DataFrame())
                if df_g.empty:
                    empty = np.zeros(n, dtype=bool)
                    if dir_val in ("BULL", "BOTH"): bull_gate_arrs.append((empty, logic_op))
                    if dir_val in ("BEAR", "BOTH"): bear_gate_arrs.append((empty, logic_op))
                    continue
                df_g = df_g.sort_values("Time").reset_index(drop=True)
                df_g, col_g = self._add_indicators_rs(df_g, ind_name, rule["params"], "Close", asset, rule_tf, None)
                col_g_m = f"{col_g}_{rule_tf}_gate"
                if col_g_m not in df.columns:
                    df_g = df_g.rename(columns={col_g: col_g_m})
                    rule_tf_min = TF_MINUTES.get(rule_tf, 60)
                    df_g["Time"] = df_g["Time"] + pd.to_timedelta(rule_tf_min, unit="m")
                    df_sub = df_g[["Time", col_g_m]].dropna()
                    df = pd.merge_asof(df.sort_values("Time"), df_sub,
                                       on="Time", direction="backward")
                    df[col_g_m] = df[col_g_m].ffill()
                gate_arr = df[col_g_m].values.astype(float)

            if op == ">":   g_met = gate_arr > target
            elif op == "<": g_met = gate_arr < target
            else:           g_met = np.round(gate_arr, 2) == round(target, 2)
            if dir_val in ("BULL", "BOTH"): bull_gate_arrs.append((g_met, logic_op))
            if dir_val in ("BEAR", "BOTH"): bear_gate_arrs.append((g_met, logic_op))

        def _collapse(arrays):
            result = np.ones(n, dtype=bool)
            i = 0
            while i < len(arrays):
                gm, lop = arrays[i]
                if lop == "OR" and i + 1 < len(arrays):
                    ngm, _ = arrays[i + 1]; gm = gm | ngm; i += 2
                else:
                    i += 1
                result &= gm
            return result

        gate_bull_arr = _collapse(bull_gate_arrs)
        gate_bear_arr = _collapse(bear_gate_arrs)
        df["Gate_Pass_Bull"] = gate_bull_arr.astype(int)
        df["Gate_Pass_Bear"] = gate_bear_arr.astype(int)
        df["Gate_Pass"]      = (gate_bull_arr & gate_bear_arr).astype(int)

        stf_scores = df["STF_Score"].values

        # ── Phase 0.2: shared vectorized detector (quant overlay + threshold) ──
        wants_bull_arr, wants_bear_arr = detect_signals_vec(
            df, entry_trigger, entry_mode)

        if filter_op == ">":
            wants_bull_arr = wants_bull_arr & (stf_scores >  filter_val)
            wants_bear_arr = wants_bear_arr & (stf_scores < -filter_val)
        elif filter_op == "<":
            wants_bull_arr = wants_bull_arr & (stf_scores <  filter_val)
            wants_bear_arr = wants_bear_arr & (stf_scores > -filter_val)

        return df, wants_bull_arr, wants_bear_arr, active_rules_data

    # ─────────────────────────────────────────────────────────────────────────
    # Quick price + indicator overview chart (unused in main flow, kept for dev)
    # ─────────────────────────────────────────────────────────────────────────
    def show_chart(self):
        import plotly.graph_objects as go  # lazy: only on-demand backtest charts need plotly
        from plotly.subplots import make_subplots
        assets = self.get_asset_list()
        if not assets:
            return
        asset = assets[0]
        tf    = self.chart_tf1_menu.get()
        df    = self.bridge.get_prices(symbol=asset, interval=tf, limit=150)
        if df.empty:
            return
        df, _ = IndicatorFactory.add_indicators(df, "SMA_Direction", "20")
        df, _ = IndicatorFactory.add_indicators(df, "RSI", "14")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.7, 0.3], vertical_spacing=0.05)
        fig.add_trace(go.Candlestick(
            x=df["Time"], open=df["Open"], high=df["High"],
            low=df["Low"],  close=df["Close"], name="Price"), row=1, col=1)
        fig.add_trace(go.Scattergl(
            x=df["Time"], y=df["SMA_20"],
            line=dict(color="orange"), name="SMA 20"), row=1, col=1)
        fig.add_trace(go.Scattergl(
            x=df["Time"], y=df["RSI_14"],
            line=dict(color="purple"), name="RSI 14"), row=2, col=1)
        fig.update_layout(title=f"{asset} Overview (TF: {tf})",
                          template="plotly_dark", height=700)
        fd, html_path = tempfile.mkstemp(
            suffix=".html", prefix=f"chart_{asset}_{tf}_")
        os.close(fd)
        fig.write_html(html_path, include_plotlyjs="cdn", full_html=True)
        try:
            os.startfile(html_path)
        except Exception as ex:
            logger.error("Browser open failed: %s", ex)