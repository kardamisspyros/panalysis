#!/usr/bin/env python3
"""
visual_qa.py — Headful Visual QA harness for No-Code Quant Bot v3.6.

Launches a real QuantBotApp with zero API calls, injects a pre-defined mock
WaterfallResultEvent through the live EventBus, waits for the UI to re-render,
captures a screenshot of the window region, then exits.

The screenshot is saved and can be read by Claude's vision via /visual-test.

Usage
-----
    python visual_qa.py --scenario BULL_SINGLE --out screenshots/bull_single.png
    python visual_qa.py --scenario BEAR_SINGLE
    python visual_qa.py --scenario GATE_FAIL_BULL
    python visual_qa.py --list
    python visual_qa.py --help

Exit codes
----------
    0  screenshot saved successfully
    1  window not found or app crash during startup
    2  unknown scenario name
    3  unsupported platform (not Windows)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── Platform guard ────────────────────────────────────────────────────────────
if sys.platform != "win32":
    print(
        "visual_qa.py: Windows only — PIL.ImageGrab requires a Win32 display.",
        file=sys.stderr,
    )
    sys.exit(3)


# ── Scenario registry ─────────────────────────────────────────────────────────
#
# Each scenario defines the WaterfallResultEvent payload that will be injected
# into the live QuantBotApp after it has fully rendered its initial state.
#
# Keys mirror WaterfallResultEvent fields; all others default to safe values.

_SCENARIOS: dict[str, dict] = {
    "BULL_SINGLE": {
        "status_text": "✅ BULL SIGNAL — BTCUSDT (15m)",
        "all_signals": {
            "BTCUSDT": {
                "15": {
                    "display":   "📈 BULL LONG",
                    "mtf":        75.0,
                    "stf":        62.5,
                    "adx":        True,       # ADX ✅ Pass
                    "gate_bull":  True,
                    "gate_bear":  True,       # Gate 🟩 Pass
                }
            }
        },
        "primary_data": {
            "tf1": {
                "asset":   "BTCUSDT",
                "mtf":     75.0,
                "stf":     62.5,
                "display": "📈 BULL LONG",
            },
        },
        "atr_val": 1250.3,
        "atr_tf":  "15",
    },

    "BEAR_SINGLE": {
        "status_text": "🔴 BEAR SIGNAL — BTCUSDT (15m)",
        "all_signals": {
            "BTCUSDT": {
                "15": {
                    "display":   "📉 BEAR SHORT",
                    "mtf":       -80.0,
                    "stf":       -55.0,
                    "adx":        True,       # ADX ✅ Pass
                    "gate_bull":  True,
                    "gate_bear":  True,       # Gate 🟩 Pass
                }
            }
        },
        "primary_data": {
            "tf1": {
                "asset":   "BTCUSDT",
                "mtf":     -80.0,
                "stf":     -55.0,
                "display": "📉 BEAR SHORT",
            },
        },
        "atr_val": 1250.3,
        "atr_tf":  "15",
    },

    "GATE_FAIL_BULL": {
        "status_text": "⚠️ BULL signal — gate blocked (BTCUSDT 15m)",
        "all_signals": {
            "BTCUSDT": {
                "15": {
                    "display":   "📈 BULL LONG",
                    "mtf":        70.0,
                    "stf":        60.0,
                    "adx":        True,       # ADX ✅ Pass
                    "gate_bull":  False,      # Gate 🟥 Bull ← key assertion
                    "gate_bear":  True,
                }
            }
        },
        "primary_data": {
            "tf1": {
                "asset":   "BTCUSDT",
                "mtf":     70.0,
                "stf":     60.0,
                "display": "📈 BULL LONG",
            },
        },
        "atr_val": 1250.3,
        "atr_tf":  "15",
    },
}


# ── Event construction ────────────────────────────────────────────────────────

def _make_event(scenario_name: str):
    """Build a WaterfallResultEvent from the named scenario's payload dict."""
    from engine_events import WaterfallResultEvent, EngineState

    s     = _SCENARIOS[scenario_name]
    asset = next(iter(s["all_signals"]))

    return WaterfallResultEvent(
        engine_state       = EngineState.empty(),
        status_text        = s["status_text"],
        label_updates      = [],               # no rule-label updates needed
        gate_label_updates = [],
        primary_data       = s.get("primary_data", {}),
        all_signals        = s["all_signals"],
        chart_df1          = None,             # skip chart rendering
        chart_df2          = None,
        chart_asset        = asset,
        limit              = 200,
        threshold_tf1      = 50,
        trigger_tf1        = 0.5,
        threshold_tf2      = 50,
        trigger_tf2        = 0.5,
        filter_tf1_op      = ">=",
        filter_tf1_val     = 0.0,
        filter_tf2_op      = ">=",
        filter_tf2_val     = 0.0,
        atr_val            = s.get("atr_val"),
        atr_tf             = s.get("atr_tf", "15"),
    )


# ── Screenshot capture ────────────────────────────────────────────────────────

def _capture(app, out_path: Path) -> None:
    """
    Capture the QuantBotApp window into a PNG file.

    Uses Tkinter's winfo_root{x,y} + winfo_{width,height} to derive the
    window bbox, then adjusts for Windows DPI scaling before calling
    PIL.ImageGrab.grab(bbox=...).  Falls back to a full-screen capture if
    the window bbox yields an all-black image (DPI mismatch).
    """
    from PIL import ImageGrab
    import ctypes

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Detect Windows DPI scale (96 DPI = 100% = scale 1.0)
    try:
        raw_dpi = ctypes.windll.user32.GetDpiForSystem()
        scale   = raw_dpi / 96.0
    except Exception:
        scale = 1.0

    try:
        app.update_idletasks()
        lx = app.winfo_rootx()
        ly = app.winfo_rooty()
        lw = app.winfo_width()
        lh = app.winfo_height()

        # Convert logical Tkinter pixels → physical screen pixels
        px = int(lx * scale)
        py = int(ly * scale)
        pw = int(lw * scale)
        ph = int(lh * scale)

        img = ImageGrab.grab(bbox=(px, py, px + pw, py + ph))

        # A max-brightness of 0 means all-black → DPI mismatch or off-screen
        if img.convert("L").getextrema()[1] > 10:
            img.save(str(out_path))
            print(f"[visual_qa] Screenshot saved (window)  → {out_path}")
            return

        print("[visual_qa] Window bbox returned blank image — using full-screen fallback")

    except Exception as exc:
        print(f"[visual_qa] Window bbox capture failed ({exc}) — using full-screen fallback")

    # Full-screen fallback: always works, Claude can still identify the window
    img = ImageGrab.grab()
    img.save(str(out_path))
    print(f"[visual_qa] Screenshot saved (full screen) → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Visual QA harness — inject mock data into QuantBotApp and capture a screenshot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            ["Available scenarios:"] +
            [f"  {name:20s}  {s['status_text']}" for name, s in _SCENARIOS.items()]
        ),
    )
    p.add_argument(
        "--scenario",
        default="BULL_SINGLE",
        choices=list(_SCENARIOS),
        metavar="SCENARIO",
        help="Mock data scenario to inject. Default: BULL_SINGLE",
    )
    p.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="Output PNG path. Default: screenshots/<scenario_lower>.png",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="Print available scenario names and exit.",
    )
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    if args.list:
        print("Available scenarios:")
        for name, s in _SCENARIOS.items():
            print(f"  {name:20s}  {s['status_text']}")
        sys.exit(0)

    scenario = args.scenario
    if scenario not in _SCENARIOS:
        print(f"Unknown scenario: {scenario!r}", file=sys.stderr)
        print(f"Available: {', '.join(_SCENARIOS)}", file=sys.stderr)
        sys.exit(2)

    out_path = (
        Path(args.out) if args.out
        else Path("screenshots") / f"{scenario.lower()}.png"
    )

    print(f"[visual_qa] Starting — scenario={scenario!r}  out={out_path}")

    # ── Import QuantBotApp ────────────────────────────────────────────────────
    # Importing 'main' does NOT launch the app (the if __name__ == "__main__"
    # block is skipped).  BybitBridge / TelegramNotifier / SignalLogger all
    # initialise cleanly with missing credentials — they simply make no
    # network calls until explicitly asked.
    try:
        from main import QuantBotApp
    except Exception as exc:
        print(f"[visual_qa] FAIL — could not import QuantBotApp: {exc}", file=sys.stderr)
        sys.exit(1)

    # ── Create the app ────────────────────────────────────────────────────────
    try:
        app = QuantBotApp()
    except Exception as exc:
        print(f"[visual_qa] FAIL — QuantBotApp() raised: {exc}", file=sys.stderr)
        sys.exit(1)

    # ── Schedule: navigate to signals tab at t=700ms ─────────────────────────
    # Switches to "📊 Live Dashboard" → "📡 All Signals" so the signal rows
    # are visible when the screenshot is taken.
    def _do_nav() -> None:
        try:
            app.tabview.set("📊 Live Dashboard")
            app.dashboard_tabs.set("📡 All Signals")
            print("[visual_qa] Navigated → Live Dashboard / All Signals")
        except Exception as exc:
            print(f"[visual_qa] WARNING — tab navigation failed: {exc}", file=sys.stderr)

    # ── Schedule: inject mock event at t=800ms ────────────────────────────────
    # By 800ms the CTk mainloop has rendered all widgets.
    # The EventBus polls every 50ms, so the event drains within ~850ms.
    def _do_inject() -> None:
        print(f"[visual_qa] Injecting WaterfallResultEvent ({scenario})")
        try:
            app.bus.publish(_make_event(scenario))
        except Exception as exc:
            print(f"[visual_qa] WARNING — event injection failed: {exc}", file=sys.stderr)

    # ── Schedule: capture + exit at t=1800ms ─────────────────────────────────
    # 1000ms after injection gives the bus one drain cycle + UI repaint time.
    def _do_capture_and_quit() -> None:
        try:
            _capture(app, out_path)
        finally:
            # destroy() exits mainloop cleanly; bypass _on_closing to avoid
            # blocking Telegram shutdown during a test run.
            try:
                app.destroy()
            except Exception:
                pass

    app.after(700,  _do_nav)
    app.after(800,  _do_inject)
    app.after(1800, _do_capture_and_quit)

    # ── Run ───────────────────────────────────────────────────────────────────
    app.mainloop()

    print(f"[visual_qa] Done. Screenshot: {out_path}")
    sys.exit(0)


if __name__ == "__main__":
    main()
