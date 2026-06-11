"""
telegram_notifier.py
====================
Sends entry-signal notifications to a Telegram chat whenever the bot detects
a BULL or BEAR signal during live operation.

── SETUP ────────────────────────────────────────────────────────────────────
1. Add to your .env file:
       TELEGRAM_BOT_TOKEN=123456789:ABCDEF...
       TELEGRAM_CHAT_ID=-1001234567890

2. In main.py add 3 lines:
       from telegram_notifier import TelegramNotifier
       self.notifier = TelegramNotifier()          # inside __init__
       self.notifier.notify(asset, display, price, mtf_score, stf_score)
         └─ place this in _waterfall_worker, right after setting display

── BOT CREATION ─────────────────────────────────────────────────────────────
• Open @BotFather on Telegram → /newbot → copy the token.
• For chat_id: send /start to your bot, then visit:
    https://api.telegram.org/bot<TOKEN>/getUpdates
  and look for "chat":{"id": ...} in the JSON response.

Performance design:
  - A single persistent requests.Session reuses TCP connections (no per-send
    TLS handshake overhead).
  - A ThreadPoolExecutor with max_workers=3 caps the live thread count.
    Unbounded threading.Thread() calls could create hundreds of threads during
    a signal burst; a pool prevents that.
  - threading.RLock guards _notified_states so concurrent notify() calls from
    multiple threads never see a torn read-modify-write.
  - shutdown() lets the app drain in-flight sends before exit.
"""

import logging
import os
import sys
import threading
import time
import requests
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

logger = logging.getLogger("QuantBot.Telegram")


class TelegramNotifier:
    """
    Sends entry-signal notifications to a Telegram chat.

    Features:
      - Anti-spam: skips duplicate alerts for the same asset/state.
      - Non-blocking: every send runs in a bounded background thread pool.
      - Retry logic: retries up to 3 times on network failure (exponential back-off).
      - RESET notifications: tells you when the signal clears.
      - Thread-safe: RLock protects the anti-spam state dict.
      - Connection reuse: one persistent requests.Session for all sends.
    """

    BULL_EMOJI = "🚀"
    BEAR_EMOJI = "📉"
    RESET_EMOJI = "🔄"
    ERROR_EMOJI = "⚠️"

    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id   = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        self.enabled: bool = bool(self.bot_token and self.chat_id)

        self._base_url = (
            f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            if self.enabled else ""
        )

        # Anti-spam state — protected by _state_lock so concurrent notify()
        # calls (e.g. from a future multi-asset parallel worker) are safe.
        self._notified_states: dict[str, str] = {}
        self._state_lock = threading.RLock()

        # Persistent HTTP session: reuses the underlying TCP/TLS connection
        # across all sends instead of opening a new one each time.
        self._session = requests.Session()

        # Bounded thread pool: replaces unlimited threading.Thread() spawning.
        # max_workers=3 is plenty for sequential signal bursts; each send
        # completes in < 1 s under normal network conditions.
        self._executor = ThreadPoolExecutor(
            max_workers=3,
            thread_name_prefix="TgSend",
        )

        self._log_startup_status()

    # ──────────────────────────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────────────────────────

    def shutdown(self, wait: bool = True):
        """Drain in-flight sends and release resources. Call on app close."""
        self._executor.shutdown(wait=wait)
        self._session.close()

    # ──────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ──────────────────────────────────────────────────────────────────

    def notify(
        self,
        asset: str,
        display: str,
        price: float | None = None,
        mtf_score: float | None = None,
        stf_score: float | None = None,
        extra_info: str = ""
    ):
        """
        Primary notification method — call from _waterfall_worker on every state change.

        Parameters
        ----------
        asset      : e.g. "BTCUSDT"
        display    : waterfall display string (e.g. "🚀 ENTRY BULL", "📉 ENTRY BEAR", "🔄 RESET")
        price      : current Close price (optional)
        mtf_score  : MTF sentiment % (optional)
        stf_score  : STF sentiment % (optional)
        extra_info : any additional text appended to the message (optional)
        """
        if not self.enabled:
            return

        signal_type = self._classify_display(display)
        if signal_type is None:
            return

        with self._state_lock:
            if self._notified_states.get(asset) == signal_type:
                return
            self._notified_states[asset] = signal_type

        msg = self._format_message(
            asset, display, signal_type, price, mtf_score, stf_score, extra_info
        )
        self._executor.submit(self._send_with_retry, msg)

    def notify_live(
        self,
        asset: str,
        direction: str,
        price: float | None = None,
        mtf_score: float | None = None,
        stf_score: float | None = None,
    ):
        """Send an intra-candle live signal. Uses a separate anti-spam key ('{asset}_live')."""
        if not self.enabled:
            return
        state_key   = f"{asset}_live"
        signal_type = f"LIVE_{direction}"
        with self._state_lock:
            if self._notified_states.get(state_key) == signal_type:
                return
            self._notified_states[state_key] = signal_type
        msg = self._format_live_message(asset, direction, price, mtf_score, stf_score)
        self._executor.submit(self._send_with_retry, msg)

    def reset_live_state(self, asset: str | None = None):
        """Clear the live state so the same signal can be re-sent on the next candle."""
        with self._state_lock:
            if asset:
                self._notified_states.pop(f"{asset}_live", None)
            else:
                for k in [k for k in self._notified_states if k.endswith("_live")]:
                    del self._notified_states[k]

    def send_raw(self, text: str):
        """Send an arbitrary message without anti-spam checking. Silently ignored when disabled."""
        if not self.enabled:
            return
        self._executor.submit(self._send_with_retry, text)

    def reset_state(self, asset: str | None = None):
        """Clear tracked state. Pass an asset to clear only that one; omit to clear all."""
        with self._state_lock:
            if asset:
                self._notified_states.pop(asset, None)
            else:
                self._notified_states.clear()

    # ──────────────────────────────────────────────────────────────────
    # PRIVATE HELPERS
    # ──────────────────────────────────────────────────────────────────

    def _log_startup_status(self):
        if self.enabled:
            logger.info("TelegramNotifier: credentials found — notifications active.")
        else:
            missing = []
            if not self.bot_token:
                missing.append("TELEGRAM_BOT_TOKEN")
            if not self.chat_id:
                missing.append("TELEGRAM_CHAT_ID")
            logger.info(
                "TelegramNotifier: %s not found in .env — "
                "Telegram notifications disabled. Bot continues normally.",
                ", ".join(missing),
            )

    def _classify_display(self, display: str) -> str | None:
        """Map a waterfall display string to an internal signal category (or None to ignore)."""
        d = display.upper()
        if "PENDING BULL" in d:
            return "PENDING_BULL"
        if "PENDING BEAR" in d:
            return "PENDING_BEAR"
        if "ENTRY BULL" in d or "CROSS ENTRY BULL" in d or "ALIGN BULL" in d:
            return "IN_BULL"
        if "ENTRY BEAR" in d or "CROSS ENTRY BEAR" in d or "ALIGN BEAR" in d:
            return "IN_BEAR"
        if "RESET" in d:
            return "RESET"
        return None

    def _format_message(
        self,
        asset: str,
        display: str,
        signal_type: str,
        price: float | None,
        mtf_score: float | None,
        stf_score: float | None,
        extra_info: str
    ) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if signal_type == "PENDING_BULL":
            header = "⏳ *ΠΡΟΕΙΔΟΠΟΙΗΣΗ — PENDING BULL*"
            direction_line = "📗 Direction: *LONG / BUY*\n⚠️ _1ο TF έτοιμο — αναμονή 2ου_"
        elif signal_type == "PENDING_BEAR":
            header = "⏳ *ΠΡΟΕΙΔΟΠΟΙΗΣΗ — PENDING BEAR*"
            direction_line = "📕 Direction: *SHORT / SELL*\n⚠️ _1ο TF έτοιμο — αναμονή 2ου_"
        elif signal_type == "IN_BULL":
            header = f"{self.BULL_EMOJI} *ΕΠΙΒΕΒΑΙΩΣΗ — BULL ENTRY* {self.BULL_EMOJI}"
            direction_line = "📗 Direction: *LONG / BUY*"
        elif signal_type == "IN_BEAR":
            header = f"{self.BEAR_EMOJI} *ΕΠΙΒΕΒΑΙΩΣΗ — BEAR ENTRY* {self.BEAR_EMOJI}"
            direction_line = "📕 Direction: *SHORT / SELL*"
        else:  # RESET
            header = f"{self.RESET_EMOJI} *SIGNAL RESET*"
            direction_line = "⬜ Signal cleared — Watching for next entry"

        lines = [
            header,
            "━━━━━━━━━━━━━━━━━━━━",
            f"🏷  Asset:  *{asset}*",
            direction_line,
        ]

        if price is not None:
            lines.append(f"💲 Price:   `{price:,.4f}`")

        if mtf_score is not None:
            mtf_bar = self._score_bar(mtf_score)
            lines.append(f"📊 MTF:     `{mtf_score:+.1f}%`  {mtf_bar}")

        if stf_score is not None:
            stf_bar = self._score_bar(stf_score)
            lines.append(f"📈 STF:     `{stf_score:+.1f}%`  {stf_bar}")

        if extra_info:
            lines.append(f"ℹ️  {extra_info}")

        lines += [
            "━━━━━━━━━━━━━━━━━━━━",
            f"🕐 Time: `{now}`",
            "_QuantBot v3.6 — Auto Signal_"
        ]

        return "\n".join(lines)

    def _format_live_message(
        self,
        asset: str,
        direction: str,
        price: float | None,
        mtf_score: float | None,
        stf_score: float | None,
    ) -> str:
        now      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dir_line = "📗 Direction: *LONG / BUY*" if direction == "BULL" else "📕 Direction: *SHORT / SELL*"
        lines = [
            f"⚡ *LIVE {direction} SIGNAL* ⚡",
            "━━━━━━━━━━━━━━━━━━━━",
            "_Intra-candle — await close for confirmation_",
            f"🏷  Asset:  *{asset}*",
            dir_line,
        ]
        if price is not None:
            lines.append(f"💲 Price:   `{price:,.4f}`")
        if mtf_score is not None:
            lines.append(f"📊 MTF:     `{mtf_score:+.1f}%`  {self._score_bar(mtf_score)}")
        if stf_score is not None:
            lines.append(f"📈 STF:     `{stf_score:+.1f}%`  {self._score_bar(stf_score)}")
        lines += [
            "━━━━━━━━━━━━━━━━━━━━",
            f"🕐 Time: `{now}`",
            "_QuantBot — Confirmed signal follows on candle close_",
        ]
        return "\n".join(lines)

    def _score_bar(self, score: float) -> str:
        """Visual emoji bar representing sentiment score in the range -100 to +100."""
        filled = min(int(abs(score) / 100 * 5), 5)
        if score > 0:
            return "🟩" * filled + "⬜" * (5 - filled)
        elif score < 0:
            return "🟥" * filled + "⬜" * (5 - filled)
        return "⬜⬜⬜⬜⬜"

    def _send_with_retry(self, text: str, max_retries: int = 3):
        """Send *text* to Telegram. Uses the shared session for connection reuse."""
        payload = {
            "chat_id":    self.chat_id,
            "text":       text,
            "parse_mode": "Markdown",
        }

        for attempt in range(1, max_retries + 1):
            try:
                response = self._session.post(
                    self._base_url,
                    json=payload,
                    timeout=10,
                )
                if response.status_code == 200:
                    return
                logger.warning(
                    "Telegram API error [attempt %d/%d]: %s — %s",
                    attempt, max_retries,
                    response.status_code, response.text[:200],
                )
            except requests.exceptions.RequestException as e:
                logger.warning(
                    "Telegram network error [attempt %d/%d]: %s",
                    attempt, max_retries, e,
                )

            if attempt < max_retries:
                time.sleep(2 ** attempt)  # Exponential backoff: 2s, 4s


# ══════════════════════════════════════════════════════════════════════════
#  INTEGRATION GUIDE — 3 lines to add to main.py
# ══════════════════════════════════════════════════════════════════════════
#
#  STEP 1 — At the top of main.py with the other imports:
#  ───────────────────────────────────────────────────────
#  from telegram_notifier import TelegramNotifier
#
#
#  STEP 2 — Inside QuantBotApp.__init__ (e.g. after self.bridge = ...):
#  ─────────────────────────────────────────────────────────────────────
#  self.notifier = TelegramNotifier()
#
#
#  STEP 3 — Inside _waterfall_worker, right after setting final_status_text:
#  ──────────────────────────────────────────────────────────────────────────
#  current_price = data_cache.get((asset, main_tf), pd.DataFrame())
#  price_val = float(current_price['Close'].iloc[-1]) if not current_price.empty else None
#  self.notifier.notify(asset, display, price_val, mtf_score, stf_score)
#
#  STEP 4 — In QuantBotApp._on_closing (before destroy()):
#  ────────────────────────────────────────────────────────
#  self.notifier.shutdown(wait=False)
#
# ══════════════════════════════════════════════════════════════════════════
#  QUICK TEST — run this file directly:  python telegram_notifier.py
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=== TelegramNotifier Quick Test ===")
    notifier = TelegramNotifier()

    if not notifier.enabled:
        print("Credentials not found — test skipped. Bot OK.")
    else:
        print("Credentials loaded. Sending test message...")
        notifier.notify(
            asset="BTCUSDT",
            display="🚀 ENTRY BULL",
            price=67432.50,
            mtf_score=85.0,
            stf_score=72.0,
            extra_info="Test signal from TelegramNotifier",
        )
        time.sleep(3)  # Allow executor to complete the send.
        print("Done. Check your Telegram!")
    notifier.shutdown(wait=True)
